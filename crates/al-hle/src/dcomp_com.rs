//! Pure-Rust Win64 ABI `dcomp.dll` (DirectComposition) COM implementation.
//!
//! Provides the core DirectComposition device, target, and visual tree hierarchy
//! used by modern Win64 desktop apps (such as Zed GPUI) to attach composition
//! swapchains (`IDXGIFactory2::CreateSwapChainForComposition`) to native `HWND`s.
//!
//! When `IDCompositionVisual::SetContent(swapchain)` + `IDCompositionTarget::SetRoot(visual)`
//! and `IDCompositionDevice::Commit()` bind a composition swapchain to an `HWND`, this module
//! calls into `d3d12_com::bind_swapchain_hwnd` so `Present` targets and captures that window.
//!
//! Zero external crates, pure Rust `std`, authored from public Microsoft Windows SDK
//! `dcomp.h` / `dcomptypes.h` specifications (10.0.22000.0).
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dcomp/

use crate::d3d12_com::{
    D3D12ComBridge, Guid, E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_IUNKNOWN, S_OK,
};
use al_core::HleCallDisposition;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

const DCOMP_DLL: &str = "dcomp.dll";
const MIN_VALID_GUEST_PTR: usize = 0x10000;

// ---- Public DirectComposition Interface IIDs (`dcomp.h`, Windows SDK 10.0.22000.0) ----

/// `IDCompositionDevice` (`C37EA93A-E7AA-450D-B16F-9746CB0407F3`)
pub const IID_IDCOMPOSITION_DEVICE: Guid = Guid::new(
    0xC37E_A93A,
    0xE7AA,
    0x450D,
    [0xB1, 0x6F, 0x97, 0x46, 0xCB, 0x04, 0x07, 0xF3],
);

/// `IDCompositionDevice2` (`75F6468D-1B8E-447C-9BC6-75FEA80B5B25`)
pub const IID_IDCOMPOSITION_DEVICE2: Guid = Guid::new(
    0x75F6_468D,
    0x1B8E,
    0x447C,
    [0x9B, 0xC6, 0x75, 0xFE, 0xA8, 0x0B, 0x5B, 0x25],
);

/// `IDCompositionDesktopDevice` (`5F4633FE-1E08-4CB8-8C75-CE24333F5602`)
pub const IID_IDCOMPOSITION_DESKTOP_DEVICE: Guid = Guid::new(
    0x5F46_33FE,
    0x1E08,
    0x4CB8,
    [0x8C, 0x75, 0xCE, 0x24, 0x33, 0x3F, 0x56, 0x02],
);

/// `IDCompositionDevice3` (`0987CB06-F916-48BF-8D35-CE7641781BD9`)
pub const IID_IDCOMPOSITION_DEVICE3: Guid = Guid::new(
    0x0987_CB06,
    0xF916,
    0x48BF,
    [0x8D, 0x35, 0xCE, 0x76, 0x41, 0x78, 0x1B, 0xD9],
);

/// `IDCompositionTarget` (`EACDD04C-117E-4E17-88F4-D1B12B0E3D89`)
pub const IID_IDCOMPOSITION_TARGET: Guid = Guid::new(
    0xEACD_D04C,
    0x117E,
    0x4E17,
    [0x88, 0xF4, 0xD1, 0xB1, 0x2B, 0x0E, 0x3D, 0x89],
);

/// `IDCompositionVisual` (`4D93059D-097B-4651-9A60-F0F25116E2F3`)
pub const IID_IDCOMPOSITION_VISUAL: Guid = Guid::new(
    0x4D93_059D,
    0x097B,
    0x4651,
    [0x9A, 0x60, 0xF0, 0xF2, 0x51, 0x16, 0xE2, 0xF3],
);

/// `IDCompositionVisual2` (`E8DE1639-4331-4B26-BC5F-6A321D347A85`)
pub const IID_IDCOMPOSITION_VISUAL2: Guid = Guid::new(
    0xE8DE_1639,
    0x4331,
    0x4B26,
    [0xBC, 0x5F, 0x6A, 0x32, 0x1D, 0x34, 0x7A, 0x85],
);

/// `IDCompositionVisualDebug` (`FED2B808-5EB4-43A0-AEA3-35F65280F91B`)
pub const IID_IDCOMPOSITION_VISUAL_DEBUG: Guid = Guid::new(
    0xFED2_B808,
    0x5EB4,
    0x43A0,
    [0xAE, 0xA3, 0x35, 0xF6, 0x52, 0x80, 0xF9, 0x1B],
);

/// `IDCompositionVisual3` (`2775F462-B6C1-4015-B0BE-B3E7D6A4976D`)
pub const IID_IDCOMPOSITION_VISUAL3: Guid = Guid::new(
    0x2775_F462,
    0xB6C1,
    0x4015,
    [0xB0, 0xBE, 0xB3, 0xE7, 0xD6, 0xA4, 0x97, 0x6D],
);

/// `DCOMPOSITION_FRAME_STATISTICS` (40 bytes, `dcomptypes.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DcompFrameStatistics {
    pub last_frame_time: i64,
    pub current_composition_rate_num: u32,
    pub current_composition_rate_den: u32,
    pub current_time: i64,
    pub time_frequency: i64,
    pub next_estimated_frame_time: i64,
}

#[repr(C)]
struct ComVTable<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for ComVTable<N> {}

const DCOMP_OBJ_MAGIC: u64 = 0x4443_4F4D_504F_424A; // "DCOMPOBJ"

#[repr(C)]
struct DcompComObject {
    vtable: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    payload: DcompPayload,
}

enum DcompPayload {
    Device(Arc<DcompDeviceState>),
    Device2(Arc<DcompDeviceState>),
    DesktopDevice(Arc<DcompDeviceState>),
    Device3(Arc<DcompDeviceState>),
    Target {
        state: Arc<DcompDeviceState>,
        id: u64,
    },
    Visual {
        state: Arc<DcompDeviceState>,
        id: u64,
    },
    GenericObj {
        state: Arc<DcompDeviceState>,
    },
}

impl DcompPayload {
    fn state(&self) -> &Arc<DcompDeviceState> {
        match self {
            Self::Device(s)
            | Self::Device2(s)
            | Self::DesktopDevice(s)
            | Self::Device3(s)
            | Self::Target { state: s, .. }
            | Self::Visual { state: s, .. }
            | Self::GenericObj { state: s, .. } => s,
        }
    }

    fn vtable_ptr(&self) -> *const *const c_void {
        match self {
            Self::Device(_) => VTBL_DCOMP_DEVICE.0.as_ptr(),
            Self::Device2(_) => VTBL_DCOMP_DEVICE2.0.as_ptr(),
            Self::DesktopDevice(_) => VTBL_DCOMP_DESKTOP_DEVICE.0.as_ptr(),
            Self::Device3(_) => VTBL_DCOMP_DEVICE3.0.as_ptr(),
            Self::Target { .. } => VTBL_DCOMP_TARGET.0.as_ptr(),
            Self::Visual { .. } => VTBL_DCOMP_VISUAL3.0.as_ptr(),
            Self::GenericObj { .. } => VTBL_DCOMP_GENERIC.0.as_ptr(),
        }
    }
}

#[derive(Debug, Clone, Default)]
struct DcompTargetState {
    hwnd: u64,
    _topmost: bool,
    pending_root: Option<u64>,
    committed_root: Option<u64>,
}

#[derive(Debug, Clone)]
struct DcompVisualState {
    content_ptr: usize,
    content_is_addrefed_swapchain: bool,
    children: Vec<u64>,
    offset_x: f32,
    offset_y: f32,
    offset_z: f32,
    opacity: f32,
    visible: bool,
}

impl Default for DcompVisualState {
    fn default() -> Self {
        Self {
            content_ptr: 0,
            content_is_addrefed_swapchain: false,
            children: Vec::new(),
            offset_x: 0.0,
            offset_y: 0.0,
            offset_z: 0.0,
            opacity: 1.0,
            visible: true,
        }
    }
}

#[derive(Default)]
struct DcompMutableState {
    next_id: u64,
    commit_count: u64,
    targets: BTreeMap<u64, DcompTargetState>,
    visuals: BTreeMap<u64, DcompVisualState>,
}

struct DcompDeviceState {
    _rendering_device: usize,
    inner: Mutex<DcompMutableState>,
}

impl DcompDeviceState {
    fn new(rendering_device: usize) -> Arc<Self> {
        Arc::new(Self {
            _rendering_device: rendering_device,
            inner: Mutex::new(DcompMutableState {
                next_id: 1,
                commit_count: 0,
                targets: BTreeMap::new(),
                visuals: BTreeMap::new(),
            }),
        })
    }

    fn record(&self, symbol: &str) {
        crate::win64_os_ext::default_os_ext()
            .gui_apps_ext
            .record_call(DCOMP_DLL, symbol, HleCallDisposition::Handled);
    }

    fn commit(&self) -> usize {
        let bindings: Vec<(usize, u64)> = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.commit_count += 1;
            let mut out = Vec::new();
            let target_ids: Vec<u64> = inner.targets.keys().copied().collect();
            for tid in target_ids {
                let (hwnd, root_opt) = {
                    let Some(t) = inner.targets.get_mut(&tid) else {
                        continue;
                    };
                    t.committed_root = t.pending_root;
                    (t.hwnd, t.committed_root)
                };
                if hwnd == 0 {
                    continue;
                }
                let Some(root_id) = root_opt else {
                    continue;
                };
                let mut stack = vec![root_id];
                let mut visited = BTreeSet::new();
                while let Some(vid) = stack.pop() {
                    if !visited.insert(vid) {
                        continue;
                    }
                    if let Some(vis) = inner.visuals.get(&vid) {
                        if vis.content_ptr != 0 {
                            out.push((vis.content_ptr, hwnd));
                        }
                        for &child in vis.children.iter().rev() {
                            stack.push(child);
                        }
                    }
                }
            }
            out
        };

        let mut bound = 0usize;
        for (content_ptr, hwnd) in bindings {
            if unsafe { D3D12ComBridge::bind_swapchain_hwnd(content_ptr as *mut c_void, hwnd) } {
                bound += 1;
            }
        }
        self.record("IDCompositionDevice::Commit");
        bound
    }
}

impl Drop for DcompDeviceState {
    fn drop(&mut self) {
        let to_release: Vec<usize> = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner
                .visuals
                .values_mut()
                .filter_map(|v| {
                    if v.content_is_addrefed_swapchain && v.content_ptr != 0 {
                        v.content_is_addrefed_swapchain = false;
                        let p = v.content_ptr;
                        v.content_ptr = 0;
                        Some(p)
                    } else {
                        None
                    }
                })
                .collect()
        };
        for ptr_val in to_release {
            unsafe {
                release_com_raw(ptr_val as *mut c_void);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    let addr = p as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    let addr = p as usize;
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
unsafe fn valid_obj<'a>(this: *mut DcompComObject) -> Option<&'a DcompComObject> {
    if !is_valid_mut_ptr(this) || !this.is_aligned() {
        return None;
    }
    let magic = ptr::read_unaligned(ptr::addr_of!((*this).magic));
    if magic != DCOMP_OBJ_MAGIC {
        return None;
    }
    Some(&*this)
}

fn alloc_obj(payload: DcompPayload) -> *mut DcompComObject {
    let vtable = payload.vtable_ptr();
    Box::into_raw(Box::new(DcompComObject {
        vtable,
        magic: DCOMP_OBJ_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
    }))
}

#[cfg(target_arch = "x86_64")]
unsafe fn addref_com_raw(p: *mut c_void) {
    if !is_valid_mut_ptr(p) {
        return;
    }
    let vtbl = *(p as *const *const *const c_void);
    let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(1));
    let _ = add_ref(p);
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn addref_com_raw(p: *mut c_void) {
    if !is_valid_mut_ptr(p) {
        return;
    }
    let vtbl = *(p as *const *const *const c_void);
    let add_ref: unsafe extern "C" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(1));
    let _ = add_ref(p);
}

#[cfg(target_arch = "x86_64")]
unsafe fn release_com_raw(p: *mut c_void) {
    if !is_valid_mut_ptr(p) {
        return;
    }
    let vtbl = *(p as *const *const *const c_void);
    let release: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
    let _ = release(p);
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn release_com_raw(p: *mut c_void) {
    if !is_valid_mut_ptr(p) {
        return;
    }
    let vtbl = *(p as *const *const *const c_void);
    let release: unsafe extern "C" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
    let _ = release(p);
}

fn is_device_iid(iid: &Guid) -> bool {
    *iid == IID_IDCOMPOSITION_DEVICE
        || *iid == IID_IDCOMPOSITION_DEVICE2
        || *iid == IID_IDCOMPOSITION_DESKTOP_DEVICE
        || *iid == IID_IDCOMPOSITION_DEVICE3
}

fn supports_iid(payload: &DcompPayload, iid: &Guid) -> bool {
    if *iid == IID_IUNKNOWN {
        return true;
    }
    match payload {
        DcompPayload::Device(_) => *iid == IID_IDCOMPOSITION_DEVICE,
        DcompPayload::Device2(_) => *iid == IID_IDCOMPOSITION_DEVICE2,
        DcompPayload::DesktopDevice(_) => {
            *iid == IID_IDCOMPOSITION_DEVICE2 || *iid == IID_IDCOMPOSITION_DESKTOP_DEVICE
        }
        DcompPayload::Device3(_) => {
            *iid == IID_IDCOMPOSITION_DEVICE2 || *iid == IID_IDCOMPOSITION_DEVICE3
        }
        DcompPayload::Target { .. } => *iid == IID_IDCOMPOSITION_TARGET,
        DcompPayload::Visual { .. } => {
            *iid == IID_IDCOMPOSITION_VISUAL
                || *iid == IID_IDCOMPOSITION_VISUAL2
                || *iid == IID_IDCOMPOSITION_VISUAL_DEBUG
                || *iid == IID_IDCOMPOSITION_VISUAL3
        }
        DcompPayload::GenericObj { .. } => false,
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! dcomp_fn {
    ($name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty => $body:expr) => {
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret {
            $body($($arg),*)
        }
    };
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft DirectComposition SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! dcomp_fn {
    ($name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty => $body:expr) => {
        unsafe extern "C" fn $name($($arg: $ty),*) -> $ret {
            $body($($arg),*)
        }
    };
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must pass valid pointers matching the DirectComposition SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- IUnknown ----

unsafe fn qi_impl(this: *mut DcompComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    *ppv = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let iid = ptr::read_unaligned(riid);
    if supports_iid(&obj.payload, &iid) {
        obj.ref_count.fetch_add(1, Ordering::Relaxed);
        *ppv = this.cast();
        return S_OK;
    }
    let is_dev = matches!(
        &obj.payload,
        DcompPayload::Device(_)
            | DcompPayload::Device2(_)
            | DcompPayload::DesktopDevice(_)
            | DcompPayload::Device3(_)
    );
    if is_dev && is_device_iid(&iid) {
        let s = Arc::clone(obj.payload.state());
        let payload = if iid == IID_IDCOMPOSITION_DEVICE {
            DcompPayload::Device(s)
        } else if iid == IID_IDCOMPOSITION_DESKTOP_DEVICE {
            DcompPayload::DesktopDevice(s)
        } else if iid == IID_IDCOMPOSITION_DEVICE3 {
            DcompPayload::Device3(s)
        } else {
            DcompPayload::Device2(s)
        };
        *ppv = alloc_obj(payload).cast();
        return S_OK;
    }
    E_NOINTERFACE
}

unsafe fn add_ref_impl(this: *mut DcompComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe fn release_impl(this: *mut DcompComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(Box::from_raw(this));
        return 0;
    }
    prev.saturating_sub(1)
}

// ---- Device Methods ----

unsafe fn dev_commit_impl(this: *mut DcompComObject) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let _ = obj.payload.state().commit();
    S_OK
}

unsafe fn dev_wait_commit_impl(this: *mut DcompComObject) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    obj.payload
        .state()
        .record("IDCompositionDevice::WaitForCommitCompletion");
    S_OK
}

unsafe fn dev_get_frame_stats_impl(
    this: *mut DcompComObject,
    p_stats: *mut DcompFrameStatistics,
) -> i32 {
    if !is_valid_mut_ptr(p_stats) {
        return E_POINTER;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    const FREQ_HZ: i64 = 10_000_000;
    const FRAME_STEP: i64 = FREQ_HZ / 60;
    let now_100ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0i64, |d| d.as_nanos().min(i64::MAX as u128) as i64 / 100);
    ptr::write_unaligned(
        p_stats,
        DcompFrameStatistics {
            last_frame_time: now_100ns.saturating_sub(FRAME_STEP),
            current_composition_rate_num: 60,
            current_composition_rate_den: 1,
            current_time: now_100ns,
            time_frequency: FREQ_HZ,
            next_estimated_frame_time: now_100ns.saturating_add(FRAME_STEP),
        },
    );
    obj.payload
        .state()
        .record("IDCompositionDevice::GetFrameStatistics");
    S_OK
}

unsafe fn dev_create_target_for_hwnd_impl(
    this: *mut DcompComObject,
    hwnd: u64,
    topmost: i32,
    pp_target: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_target) {
        return E_POINTER;
    }
    *pp_target = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let state = Arc::clone(obj.payload.state());
    let id = {
        let mut inner = state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = inner.next_id;
        inner.next_id += 1;
        inner.targets.insert(
            id,
            DcompTargetState {
                hwnd,
                _topmost: topmost != 0,
                pending_root: None,
                committed_root: None,
            },
        );
        id
    };
    state.record("IDCompositionDesktopDevice::CreateTargetForHwnd");
    *pp_target = alloc_obj(DcompPayload::Target { state, id }).cast();
    S_OK
}

unsafe fn dev_create_visual_impl(this: *mut DcompComObject, pp_visual: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_visual) {
        return E_POINTER;
    }
    *pp_visual = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let state = Arc::clone(obj.payload.state());
    let id = {
        let mut inner = state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = inner.next_id;
        inner.next_id += 1;
        inner.visuals.insert(id, DcompVisualState::default());
        id
    };
    state.record("IDCompositionDevice::CreateVisual");
    *pp_visual = alloc_obj(DcompPayload::Visual { state, id }).cast();
    S_OK
}

unsafe fn dev_check_device_state_impl(this: *mut DcompComObject, p_valid: *mut i32) -> i32 {
    if !is_valid_mut_ptr(p_valid) {
        return E_POINTER;
    }
    let Some(_obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(p_valid, 1);
    S_OK
}

unsafe fn dev_create_generic_1_impl(this: *mut DcompComObject, pp_out: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_out) {
        return E_POINTER;
    }
    *pp_out = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    *pp_out = alloc_obj(DcompPayload::GenericObj {
        state: Arc::clone(obj.payload.state()),
    })
    .cast();
    S_OK
}

unsafe fn dev_create_surface_factory_impl(
    this: *mut DcompComObject,
    _rendering_dev: *mut c_void,
    pp_out: *mut *mut c_void,
) -> i32 {
    dev_create_generic_1_impl(this, pp_out)
}

unsafe fn dev_create_surface_impl(
    this: *mut DcompComObject,
    _w: u32,
    _h: u32,
    _fmt: u32,
    _alpha: u32,
    pp_out: *mut *mut c_void,
) -> i32 {
    dev_create_generic_1_impl(this, pp_out)
}

unsafe fn dev_create_surface_from_handle_impl(
    this: *mut DcompComObject,
    _handle: u64,
    pp_out: *mut *mut c_void,
) -> i32 {
    dev_create_generic_1_impl(this, pp_out)
}

unsafe fn dev_create_transform_group_impl(
    this: *mut DcompComObject,
    _items: *const *mut c_void,
    _count: u32,
    pp_out: *mut *mut c_void,
) -> i32 {
    dev_create_generic_1_impl(this, pp_out)
}

// ---- Target Methods ----

unsafe fn target_set_root_impl(this: *mut DcompComObject, p_visual: *mut DcompComObject) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Target { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let visual_id = if p_visual.is_null() {
        None
    } else {
        let Some(vobj) = valid_obj(p_visual) else {
            return E_INVALIDARG;
        };
        let DcompPayload::Visual { id: vid, .. } = &vobj.payload else {
            return E_INVALIDARG;
        };
        Some(*vid)
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(t) = inner.targets.get_mut(id) {
        t.pending_root = visual_id;
    } else {
        return E_INVALIDARG;
    }
    drop(inner);
    state.record("IDCompositionTarget::SetRoot");
    S_OK
}

// ---- Visual Methods (MSVC x64 vtable order, with overloads reversed per group) ----

unsafe fn vis_set_offset_x_f32_impl(this: *mut DcompComObject, x: f32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = inner.visuals.get_mut(id) {
        v.offset_x = x;
    }
    S_OK
}

unsafe fn vis_set_offset_y_f32_impl(this: *mut DcompComObject, y: f32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = inner.visuals.get_mut(id) {
        v.offset_y = y;
    }
    S_OK
}

unsafe fn vis_set_offset_z_f32_impl(this: *mut DcompComObject, z: f32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = inner.visuals.get_mut(id) {
        v.offset_z = z;
    }
    S_OK
}

unsafe fn vis_set_opacity_f32_impl(this: *mut DcompComObject, opacity: f32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = inner.visuals.get_mut(id) {
        v.opacity = opacity.clamp(0.0, 1.0);
    }
    S_OK
}

unsafe fn vis_set_visible_impl(this: *mut DcompComObject, visible: i32) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = inner.visuals.get_mut(id) {
        v.visible = visible != 0;
    }
    S_OK
}

unsafe fn vis_set_content_impl(this: *mut DcompComObject, p_content: *mut c_void) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let is_sc = !p_content.is_null() && D3D12ComBridge::is_guest_swapchain_ptr(p_content);
    if is_sc {
        addref_com_raw(p_content);
    }
    let old_release = {
        let mut inner = state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(v) = inner.visuals.get_mut(id) else {
            drop(inner);
            if is_sc {
                release_com_raw(p_content);
            }
            return E_INVALIDARG;
        };
        let prev = if v.content_is_addrefed_swapchain && v.content_ptr != 0 {
            Some(v.content_ptr)
        } else {
            None
        };
        v.content_ptr = p_content as usize;
        v.content_is_addrefed_swapchain = is_sc;
        prev
    };
    if let Some(prev_ptr) = old_release {
        release_com_raw(prev_ptr as *mut c_void);
    }
    state.record("IDCompositionVisual::SetContent");
    S_OK
}

unsafe fn vis_add_visual_impl(
    this: *mut DcompComObject,
    p_child: *mut DcompComObject,
    insert_above: i32,
    p_ref: *mut DcompComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let Some(cobj) = valid_obj(p_child) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { id: cid, .. } = &cobj.payload else {
        return E_INVALIDARG;
    };
    let ref_id = if p_ref.is_null() {
        None
    } else {
        let Some(robj) = valid_obj(p_ref) else {
            return E_INVALIDARG;
        };
        let DcompPayload::Visual { id: rid, .. } = &robj.payload else {
            return E_INVALIDARG;
        };
        Some(*rid)
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(v) = inner.visuals.get_mut(id) else {
        return E_INVALIDARG;
    };
    v.children.retain(|&c| c != *cid);
    if let Some(rid) = ref_id {
        if let Some(pos) = v.children.iter().position(|&c| c == rid) {
            let insert_at = if insert_above != 0 { pos + 1 } else { pos };
            v.children.insert(insert_at, *cid);
        } else {
            v.children.push(*cid);
        }
    } else if insert_above != 0 {
        v.children.push(*cid);
    } else {
        v.children.insert(0, *cid);
    }
    drop(inner);
    state.record("IDCompositionVisual::AddVisual");
    S_OK
}

unsafe fn vis_remove_visual_impl(this: *mut DcompComObject, p_child: *mut DcompComObject) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let Some(cobj) = valid_obj(p_child) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { id: cid, .. } = &cobj.payload else {
        return E_INVALIDARG;
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = inner.visuals.get_mut(id) {
        v.children.retain(|&c| c != *cid);
    }
    S_OK
}

unsafe fn vis_remove_all_visuals_impl(this: *mut DcompComObject) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let DcompPayload::Visual { state, id } = &obj.payload else {
        return E_INVALIDARG;
    };
    let mut inner = state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(v) = inner.visuals.get_mut(id) {
        v.children.clear();
    }
    S_OK
}

unsafe fn stub_ok_impl(_this: *mut DcompComObject) -> i32 {
    S_OK
}

// ---- Win64 ABI Thunks & VTables ----

dcomp_fn!(dc_qi(this: *mut DcompComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => qi_impl);
dcomp_fn!(dc_ar(this: *mut DcompComObject) -> u32 => add_ref_impl);
dcomp_fn!(dc_rl(this: *mut DcompComObject) -> u32 => release_impl);
dcomp_fn!(dc_commit(this: *mut DcompComObject) -> i32 => dev_commit_impl);
dcomp_fn!(dc_wait(this: *mut DcompComObject) -> i32 => dev_wait_commit_impl);
dcomp_fn!(dc_stats(this: *mut DcompComObject, p: *mut DcompFrameStatistics) -> i32 => dev_get_frame_stats_impl);
dcomp_fn!(dc_target(this: *mut DcompComObject, hwnd: u64, top: i32, pp: *mut *mut c_void) -> i32 => dev_create_target_for_hwnd_impl);
dcomp_fn!(dc_visual(this: *mut DcompComObject, pp: *mut *mut c_void) -> i32 => dev_create_visual_impl);
dcomp_fn!(dc_check(this: *mut DcompComObject, p: *mut i32) -> i32 => dev_check_device_state_impl);
dcomp_fn!(dc_gen1(this: *mut DcompComObject, pp: *mut *mut c_void) -> i32 => dev_create_generic_1_impl);
dcomp_fn!(dc_sfac(this: *mut DcompComObject, dev: *mut c_void, pp: *mut *mut c_void) -> i32 => dev_create_surface_factory_impl);
dcomp_fn!(dc_surf(this: *mut DcompComObject, w: u32, h: u32, f: u32, a: u32, pp: *mut *mut c_void) -> i32 => dev_create_surface_impl);
dcomp_fn!(dc_shnd(this: *mut DcompComObject, h: u64, pp: *mut *mut c_void) -> i32 => dev_create_surface_from_handle_impl);
dcomp_fn!(dc_tgrp(this: *mut DcompComObject, it: *const *mut c_void, n: u32, pp: *mut *mut c_void) -> i32 => dev_create_transform_group_impl);

dcomp_fn!(tgt_set_root(this: *mut DcompComObject, vis: *mut DcompComObject) -> i32 => target_set_root_impl);

dcomp_fn!(vis_ox_f(this: *mut DcompComObject, x: f32) -> i32 => vis_set_offset_x_f32_impl);
dcomp_fn!(vis_oy_f(this: *mut DcompComObject, y: f32) -> i32 => vis_set_offset_y_f32_impl);
dcomp_fn!(vis_oz_f(this: *mut DcompComObject, z: f32) -> i32 => vis_set_offset_z_f32_impl);
dcomp_fn!(vis_op_f(this: *mut DcompComObject, o: f32) -> i32 => vis_set_opacity_f32_impl);
dcomp_fn!(vis_visible(this: *mut DcompComObject, v: i32) -> i32 => vis_set_visible_impl);
dcomp_fn!(vis_content(this: *mut DcompComObject, c: *mut c_void) -> i32 => vis_set_content_impl);
dcomp_fn!(vis_add(this: *mut DcompComObject, c: *mut DcompComObject, abv: i32, r: *mut DcompComObject) -> i32 => vis_add_visual_impl);
dcomp_fn!(vis_rem(this: *mut DcompComObject, c: *mut DcompComObject) -> i32 => vis_remove_visual_impl);
dcomp_fn!(vis_rem_all(this: *mut DcompComObject) -> i32 => vis_remove_all_visuals_impl);
dcomp_fn!(dc_ok(this: *mut DcompComObject) -> i32 => stub_ok_impl);

const fn ok() -> *const c_void {
    dc_ok as *const () as *const c_void
}

const fn gen1() -> *const c_void {
    dc_gen1 as *const () as *const c_void
}

/// `IDCompositionDevice` (27 slots, `dcomp.h`).
static VTBL_DCOMP_DEVICE: ComVTable<27> = ComVTable([
    dc_qi as *const () as *const c_void,     // 0: QueryInterface
    dc_ar as *const () as *const c_void,     // 1: AddRef
    dc_rl as *const () as *const c_void,     // 2: Release
    dc_commit as *const () as *const c_void, // 3: Commit
    dc_wait as *const () as *const c_void,   // 4: WaitForCommitCompletion
    dc_stats as *const () as *const c_void,  // 5: GetFrameStatistics
    dc_target as *const () as *const c_void, // 6: CreateTargetForHwnd
    dc_visual as *const () as *const c_void, // 7: CreateVisual
    dc_surf as *const () as *const c_void,   // 8: CreateSurface
    dc_surf as *const () as *const c_void,   // 9: CreateVirtualSurface
    dc_shnd as *const () as *const c_void,   // 10: CreateSurfaceFromHandle
    dc_shnd as *const () as *const c_void,   // 11: CreateSurfaceFromHwnd
    gen1(),                                  // 12: CreateTranslateTransform
    gen1(),                                  // 13: CreateScaleTransform
    gen1(),                                  // 14: CreateRotateTransform
    gen1(),                                  // 15: CreateSkewTransform
    gen1(),                                  // 16: CreateMatrixTransform
    dc_tgrp as *const () as *const c_void,   // 17: CreateTransformGroup
    gen1(),                                  // 18: CreateTranslateTransform3D
    gen1(),                                  // 19: CreateScaleTransform3D
    gen1(),                                  // 20: CreateRotateTransform3D
    gen1(),                                  // 21: CreateMatrixTransform3D
    dc_tgrp as *const () as *const c_void,   // 22: CreateTransform3DGroup
    gen1(),                                  // 23: CreateEffectGroup
    gen1(),                                  // 24: CreateRectangleClip
    gen1(),                                  // 25: CreateAnimation
    dc_check as *const () as *const c_void,  // 26: CheckDeviceState
]);

/// `IDCompositionDevice2` (24 slots, `dcomp.h`).
static VTBL_DCOMP_DEVICE2: ComVTable<24> = ComVTable([
    dc_qi as *const () as *const c_void,     // 0: QueryInterface
    dc_ar as *const () as *const c_void,     // 1: AddRef
    dc_rl as *const () as *const c_void,     // 2: Release
    dc_commit as *const () as *const c_void, // 3: Commit
    dc_wait as *const () as *const c_void,   // 4: WaitForCommitCompletion
    dc_stats as *const () as *const c_void,  // 5: GetFrameStatistics
    dc_visual as *const () as *const c_void, // 6: CreateVisual
    dc_sfac as *const () as *const c_void,   // 7: CreateSurfaceFactory
    dc_surf as *const () as *const c_void,   // 8: CreateSurface
    dc_surf as *const () as *const c_void,   // 9: CreateVirtualSurface
    gen1(),                                  // 10: CreateTranslateTransform
    gen1(),                                  // 11: CreateScaleTransform
    gen1(),                                  // 12: CreateRotateTransform
    gen1(),                                  // 13: CreateSkewTransform
    gen1(),                                  // 14: CreateMatrixTransform
    dc_tgrp as *const () as *const c_void,   // 15: CreateTransformGroup
    gen1(),                                  // 16: CreateTranslateTransform3D
    gen1(),                                  // 17: CreateScaleTransform3D
    gen1(),                                  // 18: CreateRotateTransform3D
    gen1(),                                  // 19: CreateMatrixTransform3D
    dc_tgrp as *const () as *const c_void,   // 20: CreateTransform3DGroup
    gen1(),                                  // 21: CreateEffectGroup
    gen1(),                                  // 22: CreateRectangleClip
    gen1(),                                  // 23: CreateAnimation
]);

/// `IDCompositionDesktopDevice` (27 slots, inherits `IDCompositionDevice2`, `dcomp.h`).
static VTBL_DCOMP_DESKTOP_DEVICE: ComVTable<27> = ComVTable([
    dc_qi as *const () as *const c_void,     // 0: QueryInterface
    dc_ar as *const () as *const c_void,     // 1: AddRef
    dc_rl as *const () as *const c_void,     // 2: Release
    dc_commit as *const () as *const c_void, // 3: Commit
    dc_wait as *const () as *const c_void,   // 4: WaitForCommitCompletion
    dc_stats as *const () as *const c_void,  // 5: GetFrameStatistics
    dc_visual as *const () as *const c_void, // 6: CreateVisual
    dc_sfac as *const () as *const c_void,   // 7: CreateSurfaceFactory
    dc_surf as *const () as *const c_void,   // 8: CreateSurface
    dc_surf as *const () as *const c_void,   // 9: CreateVirtualSurface
    gen1(),                                  // 10: CreateTranslateTransform
    gen1(),                                  // 11: CreateScaleTransform
    gen1(),                                  // 12: CreateRotateTransform
    gen1(),                                  // 13: CreateSkewTransform
    gen1(),                                  // 14: CreateMatrixTransform
    dc_tgrp as *const () as *const c_void,   // 15: CreateTransformGroup
    gen1(),                                  // 16: CreateTranslateTransform3D
    gen1(),                                  // 17: CreateScaleTransform3D
    gen1(),                                  // 18: CreateRotateTransform3D
    gen1(),                                  // 19: CreateMatrixTransform3D
    dc_tgrp as *const () as *const c_void,   // 20: CreateTransform3DGroup
    gen1(),                                  // 21: CreateEffectGroup
    gen1(),                                  // 22: CreateRectangleClip
    gen1(),                                  // 23: CreateAnimation
    dc_target as *const () as *const c_void, // 24: CreateTargetForHwnd
    dc_shnd as *const () as *const c_void,   // 25: CreateSurfaceFromHandle
    dc_shnd as *const () as *const c_void,   // 26: CreateSurfaceFromHwnd
]);

/// `IDCompositionDevice3` (37 slots, inherits `IDCompositionDevice2`, `dcomp.h`).
static VTBL_DCOMP_DEVICE3: ComVTable<37> = ComVTable([
    dc_qi as *const () as *const c_void,     // 0: QueryInterface
    dc_ar as *const () as *const c_void,     // 1: AddRef
    dc_rl as *const () as *const c_void,     // 2: Release
    dc_commit as *const () as *const c_void, // 3: Commit
    dc_wait as *const () as *const c_void,   // 4: WaitForCommitCompletion
    dc_stats as *const () as *const c_void,  // 5: GetFrameStatistics
    dc_visual as *const () as *const c_void, // 6: CreateVisual
    dc_sfac as *const () as *const c_void,   // 7: CreateSurfaceFactory
    dc_surf as *const () as *const c_void,   // 8: CreateSurface
    dc_surf as *const () as *const c_void,   // 9: CreateVirtualSurface
    gen1(),                                  // 10: CreateTranslateTransform
    gen1(),                                  // 11: CreateScaleTransform
    gen1(),                                  // 12: CreateRotateTransform
    gen1(),                                  // 13: CreateSkewTransform
    gen1(),                                  // 14: CreateMatrixTransform
    dc_tgrp as *const () as *const c_void,   // 15: CreateTransformGroup
    gen1(),                                  // 16: CreateTranslateTransform3D
    gen1(),                                  // 17: CreateScaleTransform3D
    gen1(),                                  // 18: CreateRotateTransform3D
    gen1(),                                  // 19: CreateMatrixTransform3D
    dc_tgrp as *const () as *const c_void,   // 20: CreateTransform3DGroup
    gen1(),                                  // 21: CreateEffectGroup
    gen1(),                                  // 22: CreateRectangleClip
    gen1(),                                  // 23: CreateAnimation
    gen1(),                                  // 24: CreateGaussianBlurEffect
    gen1(),                                  // 25: CreateBrightnessEffect
    gen1(),                                  // 26: CreateColorMatrixEffect
    gen1(),                                  // 27: CreateShadowEffect
    gen1(),                                  // 28: CreateHueRotationEffect
    gen1(),                                  // 29: CreateSaturationEffect
    gen1(),                                  // 30: CreateTurbulenceEffect
    gen1(),                                  // 31: CreateLinearTransferEffect
    gen1(),                                  // 32: CreateTableTransferEffect
    gen1(),                                  // 33: CreateCompositeEffect
    gen1(),                                  // 34: CreateBlendEffect
    gen1(),                                  // 35: CreateArithmeticCompositeEffect
    gen1(),                                  // 36: CreateAffineTransform2DEffect
]);

/// `IDCompositionTarget` (4 slots, `dcomp.h`).
static VTBL_DCOMP_TARGET: ComVTable<4> = ComVTable([
    dc_qi as *const () as *const c_void,        // 0: QueryInterface
    dc_ar as *const () as *const c_void,        // 1: AddRef
    dc_rl as *const () as *const c_void,        // 2: Release
    tgt_set_root as *const () as *const c_void, // 3: SetRoot
]);

/// `IDCompositionVisual` -> `Visual2` -> `VisualDebug` -> `Visual3` (34 slots).
/// Overloaded methods are emitted in MSVC C++ ABI reverse declaration order per group.
static VTBL_DCOMP_VISUAL3: ComVTable<34> = ComVTable([
    dc_qi as *const () as *const c_void,       // 0: QueryInterface
    dc_ar as *const () as *const c_void,       // 1: AddRef
    dc_rl as *const () as *const c_void,       // 2: Release
    ok(),                                      // 3: SetOffsetX(IDCompositionAnimation*)
    vis_ox_f as *const () as *const c_void,    // 4: SetOffsetX(float)
    ok(),                                      // 5: SetOffsetY(IDCompositionAnimation*)
    vis_oy_f as *const () as *const c_void,    // 6: SetOffsetY(float)
    ok(),                                      // 7: SetTransform(IDCompositionTransform*)
    ok(),                                      // 8: SetTransform(const D2D_MATRIX_3X2_F&)
    ok(),                                      // 9: SetTransformParent
    ok(),                                      // 10: SetEffect
    ok(),                                      // 11: SetBitmapInterpolationMode
    ok(),                                      // 12: SetBorderMode
    ok(),                                      // 13: SetClip(IDCompositionClip*)
    ok(),                                      // 14: SetClip(const D2D_RECT_F&)
    vis_content as *const () as *const c_void, // 15: SetContent
    vis_add as *const () as *const c_void,     // 16: AddVisual
    vis_rem as *const () as *const c_void,     // 17: RemoveVisual
    vis_rem_all as *const () as *const c_void, // 18: RemoveAllVisuals
    ok(),                                      // 19: SetCompositeMode
    ok(),                                      // 20: Visual2::SetOpacityMode
    ok(),                                      // 21: Visual2::SetBackFaceVisibility
    ok(),                                      // 22: VisualDebug::EnableHeatMap
    ok(),                                      // 23: VisualDebug::DisableHeatMap
    ok(),                                      // 24: VisualDebug::EnableRedrawRegions
    ok(),                                      // 25: VisualDebug::DisableRedrawRegions
    ok(),                                      // 26: Visual3::SetDepthMode
    ok(),                                      // 27: Visual3::SetOffsetZ(IDCompositionAnimation*)
    vis_oz_f as *const () as *const c_void,    // 28: Visual3::SetOffsetZ(float)
    ok(),                                      // 29: Visual3::SetOpacity(IDCompositionAnimation*)
    vis_op_f as *const () as *const c_void,    // 30: Visual3::SetOpacity(float)
    ok(), // 31: Visual3::SetTransform(IDCompositionTransform3D*)
    ok(), // 32: Visual3::SetTransform(const D2D_MATRIX_4X4_F&)
    vis_visible as *const () as *const c_void, // 33: Visual3::SetVisible
]);

static VTBL_DCOMP_GENERIC: ComVTable<3> = ComVTable([
    dc_qi as *const () as *const c_void,
    dc_ar as *const () as *const c_void,
    dc_rl as *const () as *const c_void,
]);

// ---- Exported Entrypoints (`dcomp.dll`) ----

unsafe fn create_dcomp_device_common(
    symbol: &str,
    rendering_device: *mut c_void,
    iid: *const Guid,
    dcomposition_device: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(dcomposition_device) {
        return E_POINTER;
    }
    *dcomposition_device = ptr::null_mut();
    if !is_valid_ptr(iid) {
        return E_INVALIDARG;
    }
    let req = ptr::read_unaligned(iid);
    if !is_device_iid(&req) && req != IID_IUNKNOWN {
        return E_NOINTERFACE;
    }
    crate::win64_os_ext::default_os_ext()
        .gui_apps_ext
        .record_call(DCOMP_DLL, symbol, HleCallDisposition::Handled);
    let state = DcompDeviceState::new(rendering_device as usize);
    let payload = if req == IID_IDCOMPOSITION_DEVICE {
        DcompPayload::Device(state)
    } else if req == IID_IDCOMPOSITION_DESKTOP_DEVICE {
        DcompPayload::DesktopDevice(state)
    } else if req == IID_IDCOMPOSITION_DEVICE3 {
        DcompPayload::Device3(state)
    } else {
        // Return DesktopDevice for IDCompositionDevice2 / IUnknown queries so
        // callers can immediately QI to IDCompositionDesktopDevice or Device3.
        DcompPayload::DesktopDevice(state)
    };
    *dcomposition_device = alloc_obj(payload).cast();
    S_OK
}

dcomp_fn!(pub hle_dcomposition_create_device(
    dxgi_device: *mut c_void,
    iid: *const c_void,
    dcomposition_device: *mut *mut c_void,
) -> i32 {
    create_dcomp_device_common(
        "DCompositionCreateDevice",
        dxgi_device,
        iid.cast::<Guid>(),
        dcomposition_device,
    )
});

dcomp_fn!(pub hle_dcomposition_create_device2(
    rendering_device: *mut c_void,
    iid: *const c_void,
    dcomposition_device: *mut *mut c_void,
) -> i32 {
    create_dcomp_device_common(
        "DCompositionCreateDevice2",
        rendering_device,
        iid.cast::<Guid>(),
        dcomposition_device,
    )
});

dcomp_fn!(pub hle_dcomposition_create_device3(
    rendering_device: *mut c_void,
    iid: *const c_void,
    dcomposition_device: *mut *mut c_void,
) -> i32 {
    create_dcomp_device_common(
        "DCompositionCreateDevice3",
        rendering_device,
        iid.cast::<Guid>(),
        dcomposition_device,
    )
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcomp_device_target_visual_commit_lifecycle() {
        let mut dev: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { hle_dcomposition_create_device2(ptr::null_mut(), ptr::null(), &mut dev) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe {
                hle_dcomposition_create_device2(
                    ptr::null_mut(),
                    (&IID_IDCOMPOSITION_DESKTOP_DEVICE as *const Guid).cast(),
                    ptr::null_mut(),
                )
            },
            E_POINTER
        );
        assert_eq!(
            unsafe {
                hle_dcomposition_create_device2(
                    ptr::null_mut(),
                    (&IID_IDCOMPOSITION_DESKTOP_DEVICE as *const Guid).cast(),
                    &mut dev,
                )
            },
            S_OK
        );
        assert!(!dev.is_null());

        let obj = dev.cast::<DcompComObject>();
        let mut target: *mut c_void = ptr::null_mut();
        let mut visual: *mut c_void = ptr::null_mut();
        let mut child: *mut c_void = ptr::null_mut();
        let mut stats = DcompFrameStatistics::default();
        unsafe {
            assert_eq!(dev_get_frame_stats_impl(obj, &mut stats), S_OK);
            assert_eq!(stats.current_composition_rate_num, 60);
            assert_eq!(
                dev_create_target_for_hwnd_impl(obj, 0x1001, 1, &mut target),
                S_OK
            );
            assert_eq!(dev_create_visual_impl(obj, &mut visual), S_OK);
            assert_eq!(dev_create_visual_impl(obj, &mut child), S_OK);

            let v_obj = visual.cast::<DcompComObject>();
            let c_obj = child.cast::<DcompComObject>();
            let t_obj = target.cast::<DcompComObject>();
            assert_eq!(vis_add_visual_impl(v_obj, c_obj, 1, ptr::null_mut()), S_OK);
            assert_eq!(target_set_root_impl(t_obj, v_obj), S_OK);
            assert_eq!(dev_commit_impl(obj), S_OK);

            // QI to IDCompositionDevice3 succeeds
            let mut dev3: *mut c_void = ptr::null_mut();
            assert_eq!(qi_impl(obj, &IID_IDCOMPOSITION_DEVICE3, &mut dev3), S_OK);
            assert!(!dev3.is_null());
            assert_eq!(release_impl(dev3.cast()), 0);

            assert_eq!(release_impl(child.cast()), 0);
            assert_eq!(release_impl(visual.cast()), 0);
            assert_eq!(release_impl(target.cast()), 0);
            assert_eq!(release_impl(obj), 0);
        }
    }

    #[test]
    fn non_canonical_high_guest_ptrs_rejected() {
        let low = 0x0000_0000_0000_1000usize as *mut DcompComObject;
        let high_non_canon = 0x645f_3fa8_0000_0000usize as *mut DcompComObject;
        let kernel_hi = 0xFFFF_8000_0000_0000usize as *mut DcompComObject;
        for bad in [ptr::null_mut(), low, high_non_canon, kernel_hi] {
            assert!(!is_valid_ptr(bad.cast_const()));
            assert!(!is_valid_mut_ptr(bad));
            unsafe {
                assert!(valid_obj(bad).is_none());
            }
        }
    }
}
