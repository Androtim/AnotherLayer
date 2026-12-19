//! Pure-Rust DirectManipulation COM implementation (`directmanipulation.h`).
//!
//! Covers `CLSID_DirectManipulationManager`, `CLSID_DirectManipulationSharedManager`,
//! `IDirectManipulationManager` / `Manager2` / `Manager3`,
//! `IDirectManipulationUpdateManager`, `IDirectManipulationViewport` / `Viewport2`,
//! `IDirectManipulationContent`, and `IDirectManipulationPrimaryContent` with zero
//! external crates and exact Windows SDK vtable layouts.
// Spec: https://learn.microsoft.com/en-us/windows/win32/directmanipulation/direct-manipulation-portal

use super::{
    read_guid_unaligned, CLASS_E_NOAGGREGATION, E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK,
};
use crate::d3d12_com::Guid;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const DMANIP_STATUS_BUILDING: u32 = 0;
const DMANIP_STATUS_ENABLED: u32 = 1;
const DMANIP_STATUS_DISABLED: u32 = 2;

const E_NOTIMPL_HR: i32 = 0x8000_4001u32 as i32;
const IDENTITY_3X2: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

// Public Windows SDK GUIDs (directmanipulation.h).
pub const IID_IUNKNOWN: Guid = Guid::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
pub const CLSID_DIRECT_MANIPULATION_MANAGER: Guid = Guid::new(
    0x54E2_11B6,
    0x3650,
    0x4F75,
    [0x83, 0x34, 0xFA, 0x35, 0x95, 0x98, 0xE1, 0xC5],
);
pub const CLSID_DIRECT_MANIPULATION_SHARED_MANAGER: Guid = Guid::new(
    0x9979_3286,
    0x77CC,
    0x4B57,
    [0x96, 0xDB, 0x3B, 0x35, 0x4F, 0x6F, 0x9F, 0xB5],
);
pub const CLSID_DIRECT_MANIPULATION_PRIMARY_CONTENT: Guid = Guid::new(
    0xCAA0_2661,
    0xD59E,
    0x41C7,
    [0x83, 0x93, 0x3B, 0xA3, 0xBA, 0xCB, 0x6B, 0x57],
);
pub const IID_IDIRECT_MANIPULATION_MANAGER: Guid = Guid::new(
    0xFBF5_D3B4,
    0x70C7,
    0x4163,
    [0x93, 0x22, 0x5A, 0x6F, 0x66, 0x0D, 0x6F, 0xBC],
);
pub const IID_IDIRECT_MANIPULATION_MANAGER2: Guid = Guid::new(
    0xFA10_05E9,
    0x3D16,
    0x484C,
    [0xBF, 0xC9, 0x62, 0xB6, 0x1E, 0x56, 0xEC, 0x4E],
);
pub const IID_IDIRECT_MANIPULATION_MANAGER3: Guid = Guid::new(
    0x2CB6_B33D,
    0xFFE8,
    0x488C,
    [0xB7, 0x50, 0xFB, 0xDF, 0xE8, 0x8D, 0xCA, 0x8C],
);
pub const IID_IDIRECT_MANIPULATION_UPDATE_MANAGER: Guid = Guid::new(
    0xB0AE_62FD,
    0xBE34,
    0x46E7,
    [0x9C, 0xAA, 0xD3, 0x61, 0xFA, 0xCB, 0xB9, 0xCC],
);
pub const IID_IDIRECT_MANIPULATION_VIEWPORT: Guid = Guid::new(
    0x28B8_5A3D,
    0x60A0,
    0x48BD,
    [0x9B, 0xA1, 0x5C, 0xE8, 0xD9, 0xEA, 0x3A, 0x6D],
);
pub const IID_IDIRECT_MANIPULATION_VIEWPORT2: Guid = Guid::new(
    0x923C_CAAC,
    0x61E1,
    0x4385,
    [0xB7, 0x26, 0x01, 0x7A, 0xF1, 0x89, 0x88, 0x2A],
);
pub const IID_IDIRECT_MANIPULATION_CONTENT: Guid = Guid::new(
    0xB899_62CB,
    0x3D89,
    0x442B,
    [0xBB, 0x58, 0x50, 0x98, 0xFA, 0x0F, 0x9F, 0x16],
);
pub const IID_IDIRECT_MANIPULATION_PRIMARY_CONTENT: Guid = Guid::new(
    0xC128_51E4,
    0x1698,
    0x4625,
    [0xB9, 0xB1, 0x7C, 0xA3, 0xEC, 0x18, 0x63, 0x0B],
);

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
unsafe fn unknown_add_ref(obj: *mut c_void) {
    if !is_valid_mut_ptr(obj) {
        return;
    }
    let vtbl = unsafe { *(obj as *const *const usize) };
    if vtbl.is_null() || (vtbl as usize) < MIN_VALID_GUEST_PTR {
        return;
    }
    let func_ptr = unsafe { *vtbl.add(1) };
    if func_ptr == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(func_ptr) };
    #[cfg(not(target_arch = "x86_64"))]
    let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(func_ptr) };
    let _ = unsafe { add_ref(obj) };
}

#[inline]
unsafe fn unknown_release(obj: *mut c_void) {
    if !is_valid_mut_ptr(obj) {
        return;
    }
    let vtbl = unsafe { *(obj as *const *const usize) };
    if vtbl.is_null() || (vtbl as usize) < MIN_VALID_GUEST_PTR {
        return;
    }
    let func_ptr = unsafe { *vtbl.add(2) };
    if func_ptr == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(func_ptr) };
    #[cfg(not(target_arch = "x86_64"))]
    let release: unsafe extern "system" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(func_ptr) };
    let _ = unsafe { release(obj) };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WinRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[inline]
unsafe fn write_matrix_3x2(matrix: *mut f32, point_count: u32, src: &[f32; 6]) -> i32 {
    if !is_valid_mut_ptr(matrix) {
        return E_POINTER;
    }
    if point_count < 6 {
        return E_INVALIDARG;
    }
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), matrix, 6);
    }
    S_OK
}

#[inline]
unsafe fn read_matrix_3x2(matrix: *const f32, point_count: u32) -> Option<[f32; 6]> {
    if !is_valid_ptr(matrix) || point_count < 6 {
        return None;
    }
    let mut out = [0.0f32; 6];
    unsafe {
        ptr::copy_nonoverlapping(matrix, out.as_mut_ptr(), 6);
    }
    Some(out)
}

#[derive(Default)]
struct ManagerState {
    activated_hwnds: BTreeMap<usize, bool>,
}

struct ContentState {
    rect: WinRect,
    transform: [f32; 6],
    tag_obj: usize,
    tag_id: u32,
    horiz_align: u32,
    vert_align: u32,
    viewport: Option<Arc<Mutex<ViewportState>>>,
}

impl Default for ContentState {
    fn default() -> Self {
        Self {
            rect: WinRect::default(),
            transform: IDENTITY_3X2,
            tag_obj: 0,
            tag_id: 0,
            horiz_align: 0,
            vert_align: 0,
            viewport: None,
        }
    }
}

impl Drop for ContentState {
    fn drop(&mut self) {
        if self.tag_obj != 0 {
            unsafe { unknown_release(self.tag_obj as *mut c_void) };
            self.tag_obj = 0;
        }
    }
}

struct ViewportState {
    hwnd: usize,
    status: u32,
    rect: WinRect,
    viewport_transform: [f32; 6],
    display_transform: [f32; 6],
    tag_obj: usize,
    tag_id: u32,
    next_cookie: u32,
    event_handlers: BTreeMap<u32, usize>,
    behaviors: BTreeMap<u32, usize>,
    primary_content: Arc<Mutex<ContentState>>,
}

impl ViewportState {
    fn new(hwnd: usize) -> Self {
        Self {
            hwnd,
            status: DMANIP_STATUS_BUILDING,
            rect: WinRect::default(),
            viewport_transform: IDENTITY_3X2,
            display_transform: IDENTITY_3X2,
            tag_obj: 0,
            tag_id: 0,
            next_cookie: 1,
            event_handlers: BTreeMap::new(),
            behaviors: BTreeMap::new(),
            primary_content: Arc::new(Mutex::new(ContentState::default())),
        }
    }
}

impl Drop for ViewportState {
    fn drop(&mut self) {
        if self.tag_obj != 0 {
            unsafe { unknown_release(self.tag_obj as *mut c_void) };
            self.tag_obj = 0;
        }
        let handlers = std::mem::take(&mut self.event_handlers);
        for (_, ptr_val) in handlers {
            unsafe { unknown_release(ptr_val as *mut c_void) };
        }
        let behaviors = std::mem::take(&mut self.behaviors);
        for (_, ptr_val) in behaviors {
            unsafe { unknown_release(ptr_val as *mut c_void) };
        }
    }
}

#[derive(Default)]
struct UpdateManagerState {
    next_cookie: u32,
    callbacks: BTreeMap<u32, usize>,
}

impl Drop for UpdateManagerState {
    fn drop(&mut self) {
        let cbs = std::mem::take(&mut self.callbacks);
        for (_, ptr_val) in cbs {
            unsafe { unknown_release(ptr_val as *mut c_void) };
        }
    }
}

#[repr(C)]
struct ManagerObj {
    vtbl: *const *const c_void,
    ref_count: AtomicU32,
    state: Arc<Mutex<ManagerState>>,
    update_mgr: Arc<Mutex<UpdateManagerState>>,
}

#[repr(C)]
struct UpdateManagerObj {
    vtbl: *const *const c_void,
    ref_count: AtomicU32,
    state: Arc<Mutex<UpdateManagerState>>,
}

#[repr(C)]
struct ViewportObj {
    vtbl: *const *const c_void,
    ref_count: AtomicU32,
    state: Arc<Mutex<ViewportState>>,
}

#[repr(C)]
struct ContentObj {
    vtbl: *const *const c_void,
    ref_count: AtomicU32,
    state: Arc<Mutex<ContentState>>,
}

#[repr(C)]
struct PrimaryContentObj {
    vtbl: *const *const c_void,
    ref_count: AtomicU32,
    state: Arc<Mutex<ContentState>>,
}

fn alloc_update_manager(state: Arc<Mutex<UpdateManagerState>>) -> *mut c_void {
    Box::into_raw(Box::new(UpdateManagerObj {
        vtbl: update_manager_vtbl(),
        ref_count: AtomicU32::new(1),
        state,
    })) as *mut c_void
}

fn alloc_viewport(state: Arc<Mutex<ViewportState>>) -> *mut c_void {
    Box::into_raw(Box::new(ViewportObj {
        vtbl: viewport2_vtbl(),
        ref_count: AtomicU32::new(1),
        state,
    })) as *mut c_void
}

fn alloc_content(state: Arc<Mutex<ContentState>>) -> *mut c_void {
    Box::into_raw(Box::new(ContentObj {
        vtbl: content_vtbl(),
        ref_count: AtomicU32::new(1),
        state,
    })) as *mut c_void
}

fn alloc_primary_content(state: Arc<Mutex<ContentState>>) -> *mut c_void {
    Box::into_raw(Box::new(PrimaryContentObj {
        vtbl: primary_content_vtbl(),
        ref_count: AtomicU32::new(1),
        state,
    })) as *mut c_void
}

// ---- IDirectManipulationManager / Manager2 / Manager3 (12 slots) ----

win64_abi_fn!(dm_mgr_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN
        || iid == IID_IDIRECT_MANIPULATION_MANAGER
        || iid == IID_IDIRECT_MANIPULATION_MANAGER2
        || iid == IID_IDIRECT_MANIPULATION_MANAGER3
    {
        unsafe {
            (*(this as *mut ManagerObj))
                .ref_count
                .fetch_add(1, Ordering::Relaxed);
            ptr::write_unaligned(ppv, this);
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
});

win64_abi_fn!(dm_mgr_add_ref(this: *mut c_void) -> u32 {
    unsafe {
        (*(this as *mut ManagerObj))
            .ref_count
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
});

win64_abi_fn!(dm_mgr_release(this: *mut c_void) -> u32 {
    let prev = unsafe {
        (*(this as *mut ManagerObj))
            .ref_count
            .fetch_sub(1, Ordering::AcqRel)
    };
    if prev == 1 {
        unsafe { drop(Box::from_raw(this as *mut ManagerObj)) };
    }
    prev.saturating_sub(1)
});

win64_abi_fn!(dm_mgr_activate(this: *mut c_void, hwnd: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *mut ManagerObj) };
    let mut guard = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.activated_hwnds.insert(hwnd as usize, true);
    S_OK
});

win64_abi_fn!(dm_mgr_deactivate(this: *mut c_void, hwnd: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *mut ManagerObj) };
    let mut guard = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.activated_hwnds.remove(&(hwnd as usize));
    S_OK
});

win64_abi_fn!(dm_mgr_register_hit_test_target(
    _this: *mut c_void,
    _hwnd: *mut c_void,
    _hit_test_hwnd: *mut c_void,
    _hit_test_type: u32,
) -> i32 {
    S_OK
});

win64_abi_fn!(dm_mgr_process_input(
    _this: *mut c_void,
    message: *const c_void,
    handled: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(handled) {
        return E_POINTER;
    }
    if !is_valid_ptr(message) {
        unsafe { ptr::write_unaligned(handled, 0) };
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(handled, 0) };
    S_OK
});

win64_abi_fn!(dm_mgr_get_update_manager(
    this: *mut c_void,
    riid: *const Guid,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(out_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid != IID_IUNKNOWN && iid != IID_IDIRECT_MANIPULATION_UPDATE_MANAGER {
        return E_NOINTERFACE;
    }
    let obj = unsafe { &*(this as *mut ManagerObj) };
    unsafe {
        ptr::write_unaligned(out_obj, alloc_update_manager(Arc::clone(&obj.update_mgr)));
    }
    S_OK
});

win64_abi_fn!(dm_mgr_create_viewport(
    _this: *mut c_void,
    _frame_info: *mut c_void,
    hwnd: *mut c_void,
    riid: *const Guid,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(out_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid != IID_IUNKNOWN
        && iid != IID_IDIRECT_MANIPULATION_VIEWPORT
        && iid != IID_IDIRECT_MANIPULATION_VIEWPORT2
    {
        return E_NOINTERFACE;
    }
    let vp_state = Arc::new(Mutex::new(ViewportState::new(hwnd as usize)));
    vp_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .primary_content
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .viewport = Some(Arc::clone(&vp_state));
    unsafe {
        ptr::write_unaligned(out_obj, alloc_viewport(vp_state));
    }
    S_OK
});

win64_abi_fn!(dm_mgr_create_content(
    _this: *mut c_void,
    _frame_info: *mut c_void,
    clsid: *const Guid,
    riid: *const Guid,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(out_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
    let Some(cls) = (unsafe { read_guid_unaligned(clsid) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if cls != CLSID_DIRECT_MANIPULATION_PRIMARY_CONTENT {
        return super::REGDB_E_CLASSNOTREG;
    }
    let state = Arc::new(Mutex::new(ContentState::default()));
    let ptr_out = if iid == IID_IDIRECT_MANIPULATION_PRIMARY_CONTENT {
        alloc_primary_content(state)
    } else if iid == IID_IUNKNOWN || iid == IID_IDIRECT_MANIPULATION_CONTENT {
        alloc_content(state)
    } else {
        return E_NOINTERFACE;
    };
    unsafe { ptr::write_unaligned(out_obj, ptr_out) };
    S_OK
});

win64_abi_fn!(dm_mgr_create_behavior(
    _this: *mut c_void,
    _clsid: *const Guid,
    _riid: *const Guid,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(out_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
    E_NOTIMPL_HR
});

win64_abi_fn!(dm_mgr_get_service(
    _this: *mut c_void,
    _clsid: *const Guid,
    _riid: *const Guid,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(out_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
    E_NOINTERFACE
});

fn manager3_vtbl() -> *const *const c_void {
    static VTBL: OnceLock<[usize; 12]> = OnceLock::new();
    VTBL.get_or_init(|| {
        [
            dm_mgr_qi as *const () as usize,
            dm_mgr_add_ref as *const () as usize,
            dm_mgr_release as *const () as usize,
            dm_mgr_activate as *const () as usize,
            dm_mgr_deactivate as *const () as usize,
            dm_mgr_register_hit_test_target as *const () as usize,
            dm_mgr_process_input as *const () as usize,
            dm_mgr_get_update_manager as *const () as usize,
            dm_mgr_create_viewport as *const () as usize,
            dm_mgr_create_content as *const () as usize,
            dm_mgr_create_behavior as *const () as usize,
            dm_mgr_get_service as *const () as usize,
        ]
    })
    .as_ptr()
    .cast()
}

// ---- IDirectManipulationUpdateManager (6 slots) ----

win64_abi_fn!(dm_upd_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN || iid == IID_IDIRECT_MANIPULATION_UPDATE_MANAGER {
        unsafe {
            (*(this as *mut UpdateManagerObj))
                .ref_count
                .fetch_add(1, Ordering::Relaxed);
            ptr::write_unaligned(ppv, this);
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
});

win64_abi_fn!(dm_upd_add_ref(this: *mut c_void) -> u32 {
    unsafe {
        (*(this as *mut UpdateManagerObj))
            .ref_count
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
});

win64_abi_fn!(dm_upd_release(this: *mut c_void) -> u32 {
    let prev = unsafe {
        (*(this as *mut UpdateManagerObj))
            .ref_count
            .fetch_sub(1, Ordering::AcqRel)
    };
    if prev == 1 {
        unsafe { drop(Box::from_raw(this as *mut UpdateManagerObj)) };
    }
    prev.saturating_sub(1)
});

win64_abi_fn!(dm_upd_register_wait_handle_callback(
    this: *mut c_void,
    _handle: *mut c_void,
    event_handler: *mut c_void,
    cookie: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(cookie) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(cookie, 0) };
    if !is_valid_mut_ptr(event_handler) {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *mut UpdateManagerObj) };
    let mut guard = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.next_cookie = guard.next_cookie.wrapping_add(1).max(1);
    let c = guard.next_cookie;
    unsafe { unknown_add_ref(event_handler) };
    guard.callbacks.insert(c, event_handler as usize);
    unsafe { ptr::write_unaligned(cookie, c) };
    S_OK
});

win64_abi_fn!(dm_upd_unregister_wait_handle_callback(this: *mut c_void, cookie: u32) -> i32 {
    let obj = unsafe { &*(this as *mut UpdateManagerObj) };
    let removed = {
        let mut guard = obj
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.callbacks.remove(&cookie)
    };
    if let Some(handler_ptr) = removed {
        unsafe { unknown_release(handler_ptr as *mut c_void) };
        S_OK
    } else {
        E_INVALIDARG
    }
});

win64_abi_fn!(dm_upd_update(_this: *mut c_void, _frame_info: *mut c_void) -> i32 {
    S_OK
});

fn update_manager_vtbl() -> *const *const c_void {
    static VTBL: OnceLock<[usize; 6]> = OnceLock::new();
    VTBL.get_or_init(|| {
        [
            dm_upd_qi as *const () as usize,
            dm_upd_add_ref as *const () as usize,
            dm_upd_release as *const () as usize,
            dm_upd_register_wait_handle_callback as *const () as usize,
            dm_upd_unregister_wait_handle_callback as *const () as usize,
            dm_upd_update as *const () as usize,
        ]
    })
    .as_ptr()
    .cast()
}

// ---- IDirectManipulationViewport / Viewport2 (34 slots) ----

win64_abi_fn!(dm_vp_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN
        || iid == IID_IDIRECT_MANIPULATION_VIEWPORT
        || iid == IID_IDIRECT_MANIPULATION_VIEWPORT2
    {
        unsafe {
            (*(this as *mut ViewportObj))
                .ref_count
                .fetch_add(1, Ordering::Relaxed);
            ptr::write_unaligned(ppv, this);
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
});

win64_abi_fn!(dm_vp_add_ref(this: *mut c_void) -> u32 {
    unsafe {
        (*(this as *mut ViewportObj))
            .ref_count
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
});

win64_abi_fn!(dm_vp_release(this: *mut c_void) -> u32 {
    let prev = unsafe {
        (*(this as *mut ViewportObj))
            .ref_count
            .fetch_sub(1, Ordering::AcqRel)
    };
    if prev == 1 {
        unsafe { drop(Box::from_raw(this as *mut ViewportObj)) };
    }
    prev.saturating_sub(1)
});

win64_abi_fn!(dm_vp_enable(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *mut ViewportObj) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .status = DMANIP_STATUS_ENABLED;
    S_OK
});

win64_abi_fn!(dm_vp_disable(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *mut ViewportObj) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .status = DMANIP_STATUS_DISABLED;
    S_OK
});

win64_abi_fn!(dm_vp_set_contact(_this: *mut c_void, _pointer_id: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_release_contact(_this: *mut c_void, _pointer_id: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_release_all_contacts(_this: *mut c_void) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_get_status(this: *mut c_void, status: *mut u32) -> i32 {
    if !is_valid_mut_ptr(status) {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let val = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .status;
    unsafe { ptr::write_unaligned(status, val) };
    S_OK
});

win64_abi_fn!(dm_vp_get_tag(
    this: *mut c_void,
    riid: *const Guid,
    out_obj: *mut *mut c_void,
    out_id: *mut u32,
) -> i32 {
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let (tag_obj, tag_id) = {
        let g = obj
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (g.tag_obj, g.tag_id)
    };
    if is_valid_mut_ptr(out_id) {
        unsafe { ptr::write_unaligned(out_id, tag_id) };
    }
    if is_valid_mut_ptr(out_obj) {
        unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
        if tag_obj != 0 && unsafe { read_guid_unaligned(riid) }.is_some() {
            unsafe {
                unknown_add_ref(tag_obj as *mut c_void);
                ptr::write_unaligned(out_obj, tag_obj as *mut c_void);
            }
        }
    }
    S_OK
});

win64_abi_fn!(dm_vp_set_tag(this: *mut c_void, tag_obj: *mut c_void, id: u32) -> i32 {
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let new_ptr = if is_valid_mut_ptr(tag_obj) {
        unsafe { unknown_add_ref(tag_obj) };
        tag_obj as usize
    } else {
        0
    };
    let old_ptr = {
        let mut g = obj
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = g.tag_obj;
        g.tag_obj = new_ptr;
        g.tag_id = id;
        prev
    };
    if old_ptr != 0 {
        unsafe { unknown_release(old_ptr as *mut c_void) };
    }
    S_OK
});

win64_abi_fn!(dm_vp_get_viewport_rect(this: *mut c_void, rect: *mut WinRect) -> i32 {
    if !is_valid_mut_ptr(rect) {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let r = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .rect;
    unsafe { ptr::write_unaligned(rect, r) };
    S_OK
});

win64_abi_fn!(dm_vp_set_viewport_rect(this: *mut c_void, rect: *const WinRect) -> i32 {
    if !is_valid_ptr(rect) {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let r = unsafe { ptr::read_unaligned(rect) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .rect = r;
    S_OK
});

win64_abi_fn!(dm_vp_zoom_to_rect(
    _this: *mut c_void,
    _left: f32,
    _top: f32,
    _right: f32,
    _bottom: f32,
    _animate: i32,
) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_set_viewport_transform(
    this: *mut c_void,
    matrix: *const f32,
    point_count: u32,
) -> i32 {
    let Some(m) = (unsafe { read_matrix_3x2(matrix, point_count) }) else {
        return E_INVALIDARG;
    };
    let obj = unsafe { &*(this as *mut ViewportObj) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .viewport_transform = m;
    S_OK
});

win64_abi_fn!(dm_vp_sync_display_transform(
    this: *mut c_void,
    matrix: *const f32,
    point_count: u32,
) -> i32 {
    let Some(m) = (unsafe { read_matrix_3x2(matrix, point_count) }) else {
        return E_INVALIDARG;
    };
    let obj = unsafe { &*(this as *mut ViewportObj) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .display_transform = m;
    S_OK
});

win64_abi_fn!(dm_vp_get_primary_content(
    this: *mut c_void,
    riid: *const Guid,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(out_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let content_state = Arc::clone(
        &obj.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .primary_content,
    );
    let ptr_out = if iid == IID_IDIRECT_MANIPULATION_PRIMARY_CONTENT {
        alloc_primary_content(content_state)
    } else if iid == IID_IUNKNOWN || iid == IID_IDIRECT_MANIPULATION_CONTENT {
        alloc_content(content_state)
    } else {
        return E_NOINTERFACE;
    };
    unsafe { ptr::write_unaligned(out_obj, ptr_out) };
    S_OK
});

win64_abi_fn!(dm_vp_add_content(_this: *mut c_void, _content: *mut c_void) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_remove_content(_this: *mut c_void, _content: *mut c_void) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_set_viewport_options(_this: *mut c_void, _options: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_add_configuration(_this: *mut c_void, _config: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_remove_configuration(_this: *mut c_void, _config: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_activate_configuration(_this: *mut c_void, _config: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_set_manual_gesture(_this: *mut c_void, _config: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_set_chaining(_this: *mut c_void, _enabled_types: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_add_event_handler(
    this: *mut c_void,
    _hwnd: *mut c_void,
    event_handler: *mut c_void,
    cookie: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(cookie) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(cookie, 0) };
    if !is_valid_mut_ptr(event_handler) {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let mut g = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.next_cookie = g.next_cookie.wrapping_add(1).max(1);
    let c = g.next_cookie;
    unsafe { unknown_add_ref(event_handler) };
    g.event_handlers.insert(c, event_handler as usize);
    unsafe { ptr::write_unaligned(cookie, c) };
    S_OK
});

win64_abi_fn!(dm_vp_remove_event_handler(this: *mut c_void, cookie: u32) -> i32 {
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let removed = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .event_handlers
        .remove(&cookie);
    if let Some(h) = removed {
        unsafe { unknown_release(h as *mut c_void) };
        S_OK
    } else {
        E_INVALIDARG
    }
});

win64_abi_fn!(dm_vp_set_input_mode(_this: *mut c_void, _mode: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_set_update_mode(_this: *mut c_void, _mode: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_stop(_this: *mut c_void) -> i32 {
    S_OK
});

win64_abi_fn!(dm_vp_abandon(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let (handlers, behaviors) = {
        let mut g = obj
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.status = DMANIP_STATUS_DISABLED;
        let _ = g.hwnd;
        (
            std::mem::take(&mut g.event_handlers),
            std::mem::take(&mut g.behaviors),
        )
    };
    for (_, h) in handlers {
        unsafe { unknown_release(h as *mut c_void) };
    }
    for (_, b) in behaviors {
        unsafe { unknown_release(b as *mut c_void) };
    }
    S_OK
});

win64_abi_fn!(dm_vp_add_behavior(
    this: *mut c_void,
    behavior: *mut c_void,
    cookie: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(cookie) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(cookie, 0) };
    if !is_valid_mut_ptr(behavior) {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let mut g = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.next_cookie = g.next_cookie.wrapping_add(1).max(1);
    let c = g.next_cookie;
    unsafe { unknown_add_ref(behavior) };
    g.behaviors.insert(c, behavior as usize);
    unsafe { ptr::write_unaligned(cookie, c) };
    S_OK
});

win64_abi_fn!(dm_vp_remove_behavior(this: *mut c_void, cookie: u32) -> i32 {
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let removed = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .behaviors
        .remove(&cookie);
    if let Some(b) = removed {
        unsafe { unknown_release(b as *mut c_void) };
        S_OK
    } else {
        E_INVALIDARG
    }
});

win64_abi_fn!(dm_vp_remove_all_behaviors(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *mut ViewportObj) };
    let behaviors = std::mem::take(
        &mut obj
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .behaviors,
    );
    for (_, b) in behaviors {
        unsafe { unknown_release(b as *mut c_void) };
    }
    S_OK
});

fn viewport2_vtbl() -> *const *const c_void {
    static VTBL: OnceLock<[usize; 34]> = OnceLock::new();
    VTBL.get_or_init(|| {
        [
            dm_vp_qi as *const () as usize,
            dm_vp_add_ref as *const () as usize,
            dm_vp_release as *const () as usize,
            dm_vp_enable as *const () as usize,
            dm_vp_disable as *const () as usize,
            dm_vp_set_contact as *const () as usize,
            dm_vp_release_contact as *const () as usize,
            dm_vp_release_all_contacts as *const () as usize,
            dm_vp_get_status as *const () as usize,
            dm_vp_get_tag as *const () as usize,
            dm_vp_set_tag as *const () as usize,
            dm_vp_get_viewport_rect as *const () as usize,
            dm_vp_set_viewport_rect as *const () as usize,
            dm_vp_zoom_to_rect as *const () as usize,
            dm_vp_set_viewport_transform as *const () as usize,
            dm_vp_sync_display_transform as *const () as usize,
            dm_vp_get_primary_content as *const () as usize,
            dm_vp_add_content as *const () as usize,
            dm_vp_remove_content as *const () as usize,
            dm_vp_set_viewport_options as *const () as usize,
            dm_vp_add_configuration as *const () as usize,
            dm_vp_remove_configuration as *const () as usize,
            dm_vp_activate_configuration as *const () as usize,
            dm_vp_set_manual_gesture as *const () as usize,
            dm_vp_set_chaining as *const () as usize,
            dm_vp_add_event_handler as *const () as usize,
            dm_vp_remove_event_handler as *const () as usize,
            dm_vp_set_input_mode as *const () as usize,
            dm_vp_set_update_mode as *const () as usize,
            dm_vp_stop as *const () as usize,
            dm_vp_abandon as *const () as usize,
            dm_vp_add_behavior as *const () as usize,
            dm_vp_remove_behavior as *const () as usize,
            dm_vp_remove_all_behaviors as *const () as usize,
        ]
    })
    .as_ptr()
    .cast()
}

// ---- IDirectManipulationContent (11 slots) ----

win64_abi_fn!(dm_cnt_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN || iid == IID_IDIRECT_MANIPULATION_CONTENT {
        unsafe {
            (*(this as *mut ContentObj))
                .ref_count
                .fetch_add(1, Ordering::Relaxed);
            ptr::write_unaligned(ppv, this);
        }
        S_OK
    } else if iid == IID_IDIRECT_MANIPULATION_PRIMARY_CONTENT {
        let obj = unsafe { &*(this as *mut ContentObj) };
        unsafe {
            ptr::write_unaligned(ppv, alloc_primary_content(Arc::clone(&obj.state)));
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
});

win64_abi_fn!(dm_cnt_add_ref(this: *mut c_void) -> u32 {
    unsafe {
        (*(this as *mut ContentObj))
            .ref_count
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
});

win64_abi_fn!(dm_cnt_release(this: *mut c_void) -> u32 {
    let prev = unsafe {
        (*(this as *mut ContentObj))
            .ref_count
            .fetch_sub(1, Ordering::AcqRel)
    };
    if prev == 1 {
        unsafe { drop(Box::from_raw(this as *mut ContentObj)) };
    }
    prev.saturating_sub(1)
});

win64_abi_fn!(dm_cnt_get_content_rect(this: *mut c_void, rect: *mut WinRect) -> i32 {
    if !is_valid_mut_ptr(rect) {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *mut ContentObj) };
    let r = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .rect;
    unsafe { ptr::write_unaligned(rect, r) };
    S_OK
});

win64_abi_fn!(dm_cnt_set_content_rect(this: *mut c_void, rect: *const WinRect) -> i32 {
    if !is_valid_ptr(rect) {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *mut ContentObj) };
    let r = unsafe { ptr::read_unaligned(rect) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .rect = r;
    S_OK
});

win64_abi_fn!(dm_cnt_get_viewport(
    this: *mut c_void,
    riid: *const Guid,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(out_obj) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid != IID_IUNKNOWN
        && iid != IID_IDIRECT_MANIPULATION_VIEWPORT
        && iid != IID_IDIRECT_MANIPULATION_VIEWPORT2
    {
        return E_NOINTERFACE;
    }
    let obj = unsafe { &*(this as *mut ContentObj) };
    let vp_opt = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .viewport
        .clone();
    if let Some(vp) = vp_opt {
        unsafe { ptr::write_unaligned(out_obj, alloc_viewport(vp)) };
        S_OK
    } else {
        E_NOINTERFACE
    }
});

win64_abi_fn!(dm_cnt_get_tag(
    this: *mut c_void,
    riid: *const Guid,
    out_obj: *mut *mut c_void,
    out_id: *mut u32,
) -> i32 {
    let obj = unsafe { &*(this as *mut ContentObj) };
    let (tag_obj, tag_id) = {
        let g = obj
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (g.tag_obj, g.tag_id)
    };
    if is_valid_mut_ptr(out_id) {
        unsafe { ptr::write_unaligned(out_id, tag_id) };
    }
    if is_valid_mut_ptr(out_obj) {
        unsafe { ptr::write_unaligned(out_obj, ptr::null_mut()) };
        if tag_obj != 0 && unsafe { read_guid_unaligned(riid) }.is_some() {
            unsafe {
                unknown_add_ref(tag_obj as *mut c_void);
                ptr::write_unaligned(out_obj, tag_obj as *mut c_void);
            }
        }
    }
    S_OK
});

win64_abi_fn!(dm_cnt_set_tag(this: *mut c_void, tag_obj: *mut c_void, id: u32) -> i32 {
    let obj = unsafe { &*(this as *mut ContentObj) };
    let new_ptr = if is_valid_mut_ptr(tag_obj) {
        unsafe { unknown_add_ref(tag_obj) };
        tag_obj as usize
    } else {
        0
    };
    let old_ptr = {
        let mut g = obj
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = g.tag_obj;
        g.tag_obj = new_ptr;
        g.tag_id = id;
        prev
    };
    if old_ptr != 0 {
        unsafe { unknown_release(old_ptr as *mut c_void) };
    }
    S_OK
});

win64_abi_fn!(dm_cnt_get_output_transform(
    this: *mut c_void,
    matrix: *mut f32,
    point_count: u32,
) -> i32 {
    let obj = unsafe { &*(this as *mut ContentObj) };
    let m = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .transform;
    unsafe { write_matrix_3x2(matrix, point_count, &m) }
});

win64_abi_fn!(dm_cnt_get_content_transform(
    this: *mut c_void,
    matrix: *mut f32,
    point_count: u32,
) -> i32 {
    let obj = unsafe { &*(this as *mut ContentObj) };
    let m = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .transform;
    unsafe { write_matrix_3x2(matrix, point_count, &m) }
});

win64_abi_fn!(dm_cnt_sync_content_transform(
    this: *mut c_void,
    matrix: *const f32,
    point_count: u32,
) -> i32 {
    let Some(m) = (unsafe { read_matrix_3x2(matrix, point_count) }) else {
        return E_INVALIDARG;
    };
    let obj = unsafe { &*(this as *mut ContentObj) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .transform = m;
    S_OK
});

fn content_vtbl() -> *const *const c_void {
    static VTBL: OnceLock<[usize; 11]> = OnceLock::new();
    VTBL.get_or_init(|| {
        [
            dm_cnt_qi as *const () as usize,
            dm_cnt_add_ref as *const () as usize,
            dm_cnt_release as *const () as usize,
            dm_cnt_get_content_rect as *const () as usize,
            dm_cnt_set_content_rect as *const () as usize,
            dm_cnt_get_viewport as *const () as usize,
            dm_cnt_get_tag as *const () as usize,
            dm_cnt_set_tag as *const () as usize,
            dm_cnt_get_output_transform as *const () as usize,
            dm_cnt_get_content_transform as *const () as usize,
            dm_cnt_sync_content_transform as *const () as usize,
        ]
    })
    .as_ptr()
    .cast()
}

// ---- IDirectManipulationPrimaryContent (12 slots) ----

win64_abi_fn!(dm_pcnt_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN || iid == IID_IDIRECT_MANIPULATION_PRIMARY_CONTENT {
        unsafe {
            (*(this as *mut PrimaryContentObj))
                .ref_count
                .fetch_add(1, Ordering::Relaxed);
            ptr::write_unaligned(ppv, this);
        }
        S_OK
    } else if iid == IID_IDIRECT_MANIPULATION_CONTENT {
        let obj = unsafe { &*(this as *mut PrimaryContentObj) };
        unsafe {
            ptr::write_unaligned(ppv, alloc_content(Arc::clone(&obj.state)));
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
});

win64_abi_fn!(dm_pcnt_add_ref(this: *mut c_void) -> u32 {
    unsafe {
        (*(this as *mut PrimaryContentObj))
            .ref_count
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
});

win64_abi_fn!(dm_pcnt_release(this: *mut c_void) -> u32 {
    let prev = unsafe {
        (*(this as *mut PrimaryContentObj))
            .ref_count
            .fetch_sub(1, Ordering::AcqRel)
    };
    if prev == 1 {
        unsafe { drop(Box::from_raw(this as *mut PrimaryContentObj)) };
    }
    prev.saturating_sub(1)
});

win64_abi_fn!(dm_pcnt_set_snap_interval(
    _this: *mut c_void,
    _motion: u32,
    _interval: f32,
    _offset: f32,
) -> i32 {
    S_OK
});

win64_abi_fn!(dm_pcnt_set_snap_points(
    _this: *mut c_void,
    _motion: u32,
    _points: *const f32,
    _point_count: u32,
) -> i32 {
    S_OK
});

win64_abi_fn!(dm_pcnt_set_snap_type(_this: *mut c_void, _motion: u32, _snap_type: u32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_pcnt_set_snap_coordinate(
    _this: *mut c_void,
    _motion: u32,
    _coord: u32,
    _origin: f32,
) -> i32 {
    S_OK
});

win64_abi_fn!(dm_pcnt_set_zoom_boundaries(_this: *mut c_void, _min: f32, _max: f32) -> i32 {
    S_OK
});

win64_abi_fn!(dm_pcnt_set_horiz_align(this: *mut c_void, align: u32) -> i32 {
    let obj = unsafe { &*(this as *mut PrimaryContentObj) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .horiz_align = align;
    S_OK
});

win64_abi_fn!(dm_pcnt_set_vert_align(this: *mut c_void, align: u32) -> i32 {
    let obj = unsafe { &*(this as *mut PrimaryContentObj) };
    obj.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .vert_align = align;
    S_OK
});

win64_abi_fn!(dm_pcnt_get_inertia_end_transform(
    this: *mut c_void,
    matrix: *mut f32,
    point_count: u32,
) -> i32 {
    let obj = unsafe { &*(this as *mut PrimaryContentObj) };
    let m = obj
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .transform;
    unsafe { write_matrix_3x2(matrix, point_count, &m) }
});

win64_abi_fn!(dm_pcnt_get_center_point(
    _this: *mut c_void,
    center_x: *mut f32,
    center_y: *mut f32,
) -> i32 {
    if !is_valid_mut_ptr(center_x) || !is_valid_mut_ptr(center_y) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(center_x, 0.0);
        ptr::write_unaligned(center_y, 0.0);
    }
    S_OK
});

fn primary_content_vtbl() -> *const *const c_void {
    static VTBL: OnceLock<[usize; 12]> = OnceLock::new();
    VTBL.get_or_init(|| {
        [
            dm_pcnt_qi as *const () as usize,
            dm_pcnt_add_ref as *const () as usize,
            dm_pcnt_release as *const () as usize,
            dm_pcnt_set_snap_interval as *const () as usize,
            dm_pcnt_set_snap_points as *const () as usize,
            dm_pcnt_set_snap_type as *const () as usize,
            dm_pcnt_set_snap_coordinate as *const () as usize,
            dm_pcnt_set_zoom_boundaries as *const () as usize,
            dm_pcnt_set_horiz_align as *const () as usize,
            dm_pcnt_set_vert_align as *const () as usize,
            dm_pcnt_get_inertia_end_transform as *const () as usize,
            dm_pcnt_get_center_point as *const () as usize,
        ]
    })
    .as_ptr()
    .cast()
}

/// Handles `CoCreateInstance` for `CLSID_DirectManipulationManager` and
/// `CLSID_DirectManipulationSharedManager`.
///
/// # Safety
/// Caller must pass a valid writable `ppv` guest pointer.
pub unsafe fn try_co_create_direct_manipulation(
    clsid: &Guid,
    p_unk_outer: *mut c_void,
    riid: &Guid,
    ppv: *mut *mut c_void,
) -> Option<i32> {
    if *clsid != CLSID_DIRECT_MANIPULATION_MANAGER
        && *clsid != CLSID_DIRECT_MANIPULATION_SHARED_MANAGER
    {
        return None;
    }
    if !p_unk_outer.is_null() {
        return Some(CLASS_E_NOAGGREGATION);
    }
    if !is_valid_mut_ptr(ppv) {
        return Some(E_POINTER);
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    if *riid != IID_IUNKNOWN
        && *riid != IID_IDIRECT_MANIPULATION_MANAGER
        && *riid != IID_IDIRECT_MANIPULATION_MANAGER2
        && *riid != IID_IDIRECT_MANIPULATION_MANAGER3
    {
        return Some(E_NOINTERFACE);
    }
    let mgr = Box::into_raw(Box::new(ManagerObj {
        vtbl: manager3_vtbl(),
        ref_count: AtomicU32::new(1),
        state: Arc::new(Mutex::new(ManagerState::default())),
        update_mgr: Arc::new(Mutex::new(UpdateManagerState::default())),
    })) as *mut c_void;
    unsafe { ptr::write_unaligned(ppv, mgr) };
    Some(S_OK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    macro_rules! dm_fn {
        (fn($($a:ty),* $(,)?) $(-> $r:ty)?) => {
            unsafe extern "win64" fn($($a),*) $(-> $r)?
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! dm_fn {
        (fn($($a:ty),* $(,)?) $(-> $r:ty)?) => {
            unsafe extern "system" fn($($a),*) $(-> $r)?
        };
    }

    unsafe fn slot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
        let vtbl = unsafe { *(obj as *const *const usize) };
        unsafe { std::mem::transmute_copy(&*vtbl.add(idx)) }
    }

    #[test]
    fn direct_manipulation_manager_viewport_content_lifecycle() {
        let mut mgr: *mut c_void = ptr::null_mut();
        let hr = unsafe {
            try_co_create_direct_manipulation(
                &CLSID_DIRECT_MANIPULATION_MANAGER,
                ptr::null_mut(),
                &IID_IDIRECT_MANIPULATION_MANAGER,
                &mut mgr,
            )
        }
        .expect("CLSID handled");
        assert_eq!(hr, S_OK);
        assert!(!mgr.is_null());

        let activate: dm_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe { slot(mgr, 3) };
        let get_upd: dm_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { slot(mgr, 7) };
        let create_vp: dm_fn!(
            fn(*mut c_void, *mut c_void, *mut c_void, *const Guid, *mut *mut c_void) -> i32
        ) = unsafe { slot(mgr, 8) };
        let rel_obj = |p: *mut c_void| -> u32 {
            let release: dm_fn!(fn(*mut c_void) -> u32) = unsafe { slot(p, 2) };
            unsafe { release(p) }
        };

        assert_eq!(unsafe { activate(mgr, 0x20000usize as *mut c_void) }, S_OK);

        let mut upd: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { get_upd(mgr, &IID_IDIRECT_MANIPULATION_UPDATE_MANAGER, &mut upd) },
            S_OK
        );
        let update: dm_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe { slot(upd, 5) };
        assert_eq!(unsafe { update(upd, ptr::null_mut()) }, S_OK);
        assert_eq!(rel_obj(upd), 0);

        let mut vp: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_vp(
                    mgr,
                    ptr::null_mut(),
                    0x20000usize as *mut c_void,
                    &IID_IDIRECT_MANIPULATION_VIEWPORT,
                    &mut vp,
                )
            },
            S_OK
        );
        let enable: dm_fn!(fn(*mut c_void) -> i32) = unsafe { slot(vp, 3) };
        let get_status: dm_fn!(fn(*mut c_void, *mut u32) -> i32) = unsafe { slot(vp, 8) };
        let set_rect: dm_fn!(fn(*mut c_void, *const WinRect) -> i32) = unsafe { slot(vp, 12) };
        let get_rect: dm_fn!(fn(*mut c_void, *mut WinRect) -> i32) = unsafe { slot(vp, 11) };
        let get_primary: dm_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { slot(vp, 16) };

        let mut st = 99u32;
        assert_eq!(unsafe { get_status(vp, &mut st) }, S_OK);
        assert_eq!(st, DMANIP_STATUS_BUILDING);
        assert_eq!(unsafe { enable(vp) }, S_OK);
        assert_eq!(unsafe { get_status(vp, &mut st) }, S_OK);
        assert_eq!(st, DMANIP_STATUS_ENABLED);

        let r_in = WinRect {
            left: 0,
            top: 0,
            right: 1280,
            bottom: 720,
        };
        let mut r_out = WinRect::default();
        assert_eq!(unsafe { set_rect(vp, &r_in) }, S_OK);
        assert_eq!(unsafe { get_rect(vp, &mut r_out) }, S_OK);
        assert_eq!(r_out, r_in);

        let mut cnt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { get_primary(vp, &IID_IDIRECT_MANIPULATION_CONTENT, &mut cnt) },
            S_OK
        );
        let get_out_xform: dm_fn!(fn(*mut c_void, *mut f32, u32) -> i32) = unsafe { slot(cnt, 8) };
        let mut m = [0.0f32; 6];
        assert_eq!(unsafe { get_out_xform(cnt, m.as_mut_ptr(), 6) }, S_OK);
        assert_eq!(m, IDENTITY_3X2);

        let qi: dm_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { slot(cnt, 0) };
        let mut pcnt: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { qi(cnt, &IID_IDIRECT_MANIPULATION_PRIMARY_CONTENT, &mut pcnt) },
            S_OK
        );
        assert_eq!(rel_obj(pcnt), 0);
        assert_eq!(rel_obj(cnt), 0);
        assert_eq!(rel_obj(vp), 0);
        assert_eq!(rel_obj(mgr), 0);
    }
}
