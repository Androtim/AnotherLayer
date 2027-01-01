//! Binary Win64 `D3D11On12`, `Direct2D 1.3`, and `DirectWrite` COM HLE bridge
//! (`ID3D11Device`, `ID3D11On12Device`, `ID3D11DeviceContext`, `IDXGIDevice`, `ID3D11Resource`,
//! `IDXGISurface`, `ID2D1Factory3`, `ID2D1Device2`, `ID2D1DeviceContext2`, `ID2D1SolidColorBrush`,
//! `ID2D1Bitmap1`, `IDWriteFactory`, `IDWriteTextFormat`) lowered onto the shared `ID3D12CommandQueue`.
//!
//! Written strictly from public Microsoft Direct3D 11On12, Direct2D, and DirectWrite COM
//! specifications.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d11on12/nf-d3d11on12-d3d11on12createdevice
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d2d1_3/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dwrite/

use crate::d3d12_com::{
    valid_com_obj, D3D12ComBridge, GuestComObject, Guid, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL,
    E_POINTER, IID_IDXGI_OBJECT, IID_IUNKNOWN, S_OK,
};
use al_core::HleCallDisposition;
use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const D3D11_D2D_MAGIC: u64 = 0x414C_4432_4431_0001;
const D3D_FEATURE_LEVEL_11_1: u32 = 0xb100;
const D3D11_D2D_MAX_USER_ADDR: usize = 0x0000_8000_0000_0000;
const MAX_PENDING_D2D_CLEARS: usize = 4_096;
const MAX_PENDING_D2D_TRANSITIONS: usize = 4_096;
const MAX_D2D_GLYPH_RECTS: usize = 16_384;

fn live_d11_d2d_objects() -> &'static Mutex<HashSet<usize>> {
    static REGISTRY: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Returns the number of live `D3d11D2dComObject` allocations currently tracked.
pub fn live_d3d11on12_com_object_count() -> usize {
    live_d11_d2d_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
}

fn is_valid_ptr<T>(p: *const T) -> bool {
    let addr = p as usize;
    addr >= 0x10000
        && addr
            .checked_add(std::mem::size_of::<T>())
            .is_some_and(|end| end <= D3D11_D2D_MAX_USER_ADDR)
}

fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    is_valid_ptr(p.cast_const())
}

fn is_valid_slice_range<T>(ptr: *const T, count: usize) -> bool {
    if count == 0 {
        return true;
    }
    let addr = ptr as usize;
    if !(0x10000..D3D11_D2D_MAX_USER_ADDR).contains(&addr) {
        return false;
    }
    let Some(bytes) = count.checked_mul(std::mem::size_of::<T>()) else {
        return false;
    };
    if bytes > isize::MAX as usize {
        return false;
    }
    addr.checked_add(bytes)
        .is_some_and(|end| end <= D3D11_D2D_MAX_USER_ADDR)
}

fn add_ref_saturating(rc: &AtomicU32) -> u32 {
    let mut cur = rc.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        let next = cur.saturating_add(1);
        match rc.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

fn sanitize_color4(raw: [f32; 4]) -> [f32; 4] {
    [
        if raw[0].is_finite() { raw[0] } else { 0.0 },
        if raw[1].is_finite() { raw[1] } else { 0.0 },
        if raw[2].is_finite() { raw[2] } else { 0.0 },
        if raw[3].is_finite() { raw[3] } else { 0.0 },
    ]
}

pub const IID_ID3D11_RESOURCE: Guid = Guid::new(
    0xdc8e_63f3,
    0xd12b,
    0x4952,
    [0xb4, 0x7b, 0x5e, 0x45, 0x02, 0x6a, 0x86, 0x2d],
);
pub const IID_ID3D11_TEXTURE2D: Guid = Guid::new(
    0x6f15_aaf2,
    0xd208,
    0x4e89,
    [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c],
);
pub const IID_ID3D11_DEVICE_CONTEXT: Guid = Guid::new(
    0xc0bf_a96c,
    0xe089,
    0x44fb,
    [0x8e, 0xaf, 0x26, 0xf8, 0x79, 0x61, 0x90, 0xda],
);
pub const IID_ID3D11_DEVICE: Guid = Guid::new(
    0xdb6f_6ddb,
    0xac77,
    0x4e88,
    [0x82, 0x53, 0x81, 0x9d, 0xf9, 0xbb, 0xf1, 0x40],
);
pub const IID_ID3D11_ON_12_DEVICE: Guid = Guid::new(
    0x8561_1e73,
    0x70a9,
    0x490e,
    [0x96, 0x14, 0xa9, 0xe3, 0x02, 0x77, 0x79, 0x04],
);
pub const IID_IDXGI_SURFACE: Guid = Guid::new(
    0xcafc_b56c,
    0x6ac3,
    0x4889,
    [0xbf, 0x47, 0x9e, 0x23, 0xbb, 0xd2, 0x60, 0xec],
);
pub const IID_IDXGI_SURFACE1: Guid = Guid::new(
    0x4ae6_3092,
    0x6327,
    0x4c1b,
    [0x80, 0xae, 0xbf, 0xe1, 0x2e, 0xa3, 0x2b, 0x86],
);
pub const IID_IDXGI_SURFACE2: Guid = Guid::new(
    0xaba4_96dd,
    0xb617,
    0x4cb8,
    [0xa8, 0x66, 0xbc, 0x44, 0xd7, 0xeb, 0x1f, 0xa2],
);
pub const IID_IDXGI_DEVICE: Guid = Guid::new(
    0x54ec_77fa,
    0x1377,
    0x44e6,
    [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
);
pub const IID_IDXGI_DEVICE1: Guid = Guid::new(
    0x77db_970f,
    0x6276,
    0x48ba,
    [0xba, 0x28, 0x07, 0x01, 0x43, 0xb4, 0x39, 0x2c],
);
pub const IID_IDXGI_DEVICE2: Guid = Guid::new(
    0x0500_8617,
    0xfbfd,
    0x4051,
    [0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9],
);
pub const IID_IDXGI_DEVICE3: Guid = Guid::new(
    0x6007_896c,
    0x3244,
    0x4afd,
    [0xbf, 0x18, 0xa6, 0xd3, 0xbe, 0xda, 0x50, 0x23],
);
pub const IID_ID2D1_FACTORY: Guid = Guid::new(
    0x0615_2247,
    0x6f50,
    0x465a,
    [0x92, 0x45, 0x11, 0x8b, 0xfd, 0x3b, 0x60, 0x07],
);
pub const IID_ID2D1_FACTORY1: Guid = Guid::new(
    0xbb12_d362,
    0xdaee,
    0x4b9a,
    [0xaa, 0x1d, 0x14, 0xba, 0x40, 0x1c, 0xfa, 0x1f],
);
pub const IID_ID2D1_FACTORY2: Guid = Guid::new(
    0x94f8_1a73,
    0x9212,
    0x4376,
    [0x9c, 0x58, 0xb1, 0x6a, 0x3a, 0x0d, 0x39, 0x92],
);
pub const IID_ID2D1_FACTORY3: Guid = Guid::new(
    0x0869_759f,
    0x4f00,
    0x413f,
    [0xb0, 0x3e, 0x2b, 0xda, 0x45, 0x40, 0x4d, 0x0f],
);
pub const IID_ID2D1_DEVICE: Guid = Guid::new(
    0x47dd_575d,
    0xac05,
    0x4cdd,
    [0x80, 0x49, 0x9b, 0x02, 0xcd, 0x16, 0xf4, 0x4c],
);
pub const IID_ID2D1_DEVICE1: Guid = Guid::new(
    0xd217_68e1,
    0x23a4,
    0x4823,
    [0xa1, 0x4b, 0x7c, 0x3e, 0xba, 0x85, 0xd6, 0x58],
);
pub const IID_ID2D1_DEVICE2: Guid = Guid::new(
    0xa444_72e1,
    0x8dfb,
    0x4e60,
    [0x84, 0x92, 0x6e, 0x28, 0x61, 0xc9, 0xca, 0x8b],
);
pub const IID_ID2D1_DEVICE_CONTEXT: Guid = Guid::new(
    0xe8f7_fe7a,
    0x191c,
    0x466d,
    [0xad, 0x95, 0x97, 0x56, 0x78, 0xbd, 0xa9, 0x98],
);
pub const IID_ID2D1_DEVICE_CONTEXT1: Guid = Guid::new(
    0xd37f_57e4,
    0x6908,
    0x459f,
    [0xa1, 0x99, 0xe7, 0x2f, 0x24, 0xf7, 0x99, 0x87],
);
pub const IID_ID2D1_DEVICE_CONTEXT2: Guid = Guid::new(
    0x394e_a6a3,
    0x0c34,
    0x4321,
    [0x95, 0x0b, 0x6c, 0xa2, 0x0f, 0x0b, 0xe6, 0xc7],
);
pub const IID_ID2D1_BITMAP: Guid = Guid::new(
    0xa229_6057,
    0xea42,
    0x4099,
    [0x98, 0x3b, 0x53, 0x9f, 0xb6, 0x50, 0x54, 0x26],
);
pub const IID_ID2D1_BITMAP1: Guid = Guid::new(
    0xa898_a84c,
    0x3873,
    0x4588,
    [0xb0, 0x8b, 0xeb, 0xbf, 0x97, 0x8d, 0xf0, 0x41],
);
pub const IID_ID2D1_SOLID_COLOR_BRUSH: Guid = Guid::new(
    0x2cd9_06a9,
    0x12e2,
    0x11dc,
    [0x9f, 0xed, 0x00, 0x11, 0x43, 0xa0, 0x55, 0xf9],
);
pub const IID_IDWRITE_FACTORY: Guid = Guid::new(
    0xb859_ee5a,
    0xd838,
    0x4b5b,
    [0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48],
);
pub const IID_IDWRITE_TEXT_FORMAT: Guid = Guid::new(
    0x9c90_6818,
    0x31d7,
    0x4fd3,
    [0xa1, 0x51, 0x7c, 0x5e, 0x22, 0x5d, 0xb5, 0x5a],
);

macro_rules! d11_com_fn {
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret {
            $body($($arg),*)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
            $body($($arg),*)
        }
    };
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) {
            $body($($arg),*)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) {
            $body($($arg),*)
        }
    };
}

#[derive(Default)]
struct PendingD2dOps {
    clears: Vec<(u64, [f32; 4], Vec<[i32; 4]>)>,
    transitions: Vec<(u64, u32, u32)>,
}

struct D3d11On12Shared {
    bridge: Arc<D3D12ComBridge>,
    primary_queue_id: u64,
    pending: Mutex<PendingD2dOps>,
}

struct WrappedResourceState {
    res_id: u64,
    in_state: u32,
    out_state: u32,
}

struct D2dBitmapState {
    res_id: u64,
}

#[derive(Default)]
struct D2dDeviceContextState {
    shared: Option<Arc<D3d11On12Shared>>,
    target_res_id: Option<u64>,
    text_aa_mode: u32,
}

#[derive(Clone, Copy)]
struct TextFormatState {
    font_size: f32,
    text_align: u32,
    para_align: u32,
}

impl Default for TextFormatState {
    fn default() -> Self {
        Self {
            font_size: 16.0,
            text_align: 0,
            para_align: 0,
        }
    }
}

#[derive(Clone)]
enum D3d11D2dPayload {
    D3d11Device(Arc<D3d11On12Shared>),
    D3d11On12Device(Arc<D3d11On12Shared>),
    DxgiDevice(Arc<D3d11On12Shared>),
    D3d11DeviceContext(Arc<D3d11On12Shared>),
    D3d11WrappedResource(Arc<WrappedResourceState>),
    DxgiSurface(Arc<WrappedResourceState>),
    D2dFactory3,
    D2dDevice2(Arc<D3d11On12Shared>),
    D2dDeviceContext2(Arc<Mutex<D2dDeviceContextState>>),
    D2dSolidColorBrush(Arc<Mutex<[f32; 4]>>),
    D2dBitmap1(Arc<D2dBitmapState>),
    DWriteFactory,
    DWriteTextFormat(Arc<Mutex<TextFormatState>>),
}

/// Binary Win64 COM object wrapper for D3D11On12, Direct2D, and DirectWrite interfaces.
#[repr(C)]
pub struct D3d11D2dComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    payload: D3d11D2dPayload,
}

fn vtable_for_payload(payload: &D3d11D2dPayload) -> *const *const c_void {
    match payload {
        D3d11D2dPayload::D3d11Device(_) => VTBL_D3D11_DEVICE.0.as_ptr(),
        D3d11D2dPayload::D3d11On12Device(_) => VTBL_D3D11_ON_12_DEVICE.0.as_ptr(),
        D3d11D2dPayload::DxgiDevice(_) => VTBL_DXGI_DEVICE.0.as_ptr(),
        D3d11D2dPayload::D3d11DeviceContext(_) => VTBL_D3D11_DEVICE_CONTEXT.0.as_ptr(),
        D3d11D2dPayload::D3d11WrappedResource(_) => VTBL_D3D11_RESOURCE.0.as_ptr(),
        D3d11D2dPayload::DxgiSurface(_) => VTBL_DXGI_SURFACE.0.as_ptr(),
        D3d11D2dPayload::D2dFactory3 => VTBL_ID2D1_FACTORY3.0.as_ptr(),
        D3d11D2dPayload::D2dDevice2(_) => VTBL_ID2D1_DEVICE2.0.as_ptr(),
        D3d11D2dPayload::D2dDeviceContext2(_) => VTBL_ID2D1_DEVICE_CONTEXT2.0.as_ptr(),
        D3d11D2dPayload::D2dSolidColorBrush(_) => VTBL_ID2D1_SOLID_COLOR_BRUSH.0.as_ptr(),
        D3d11D2dPayload::D2dBitmap1(_) => VTBL_ID2D1_BITMAP1.0.as_ptr(),
        D3d11D2dPayload::DWriteFactory => VTBL_IDWRITE_FACTORY.0.as_ptr(),
        D3d11D2dPayload::DWriteTextFormat(_) => VTBL_IDWRITE_TEXT_FORMAT.0.as_ptr(),
    }
}

fn alloc_d11_com(payload: D3d11D2dPayload) -> *mut D3d11D2dComObject {
    let lp_vtbl = vtable_for_payload(&payload);
    let ptr = Box::into_raw(Box::new(D3d11D2dComObject {
        lp_vtbl,
        magic: D3D11_D2D_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
    }));
    live_d11_d2d_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(ptr as usize);
    ptr
}

unsafe fn valid_d11_obj<'a>(ptr: *mut D3d11D2dComObject) -> Option<&'a D3d11D2dComObject> {
    if !is_valid_mut_ptr(ptr) || !ptr.is_aligned() {
        return None;
    }
    let is_live = live_d11_d2d_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(ptr as usize));
    if !is_live {
        return None;
    }
    let r = &*ptr;
    (r.magic == D3D11_D2D_MAGIC).then_some(r)
}

fn supports_d11_iid(payload: &D3d11D2dPayload, iid: &Guid) -> bool {
    if *iid == IID_IUNKNOWN {
        return true;
    }
    match payload {
        D3d11D2dPayload::D3d11Device(_) => *iid == IID_ID3D11_DEVICE,
        D3d11D2dPayload::D3d11On12Device(_) => *iid == IID_ID3D11_ON_12_DEVICE,
        D3d11D2dPayload::DxgiDevice(_) => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_DEVICE
                || *iid == IID_IDXGI_DEVICE1
                || *iid == IID_IDXGI_DEVICE2
                || *iid == IID_IDXGI_DEVICE3
        }
        D3d11D2dPayload::D3d11DeviceContext(_) => *iid == IID_ID3D11_DEVICE_CONTEXT,
        D3d11D2dPayload::D3d11WrappedResource(_) => {
            *iid == IID_ID3D11_RESOURCE || *iid == IID_ID3D11_TEXTURE2D
        }
        D3d11D2dPayload::DxgiSurface(_) => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_SURFACE
                || *iid == IID_IDXGI_SURFACE1
                || *iid == IID_IDXGI_SURFACE2
        }
        D3d11D2dPayload::D2dFactory3 => {
            *iid == IID_ID2D1_FACTORY
                || *iid == IID_ID2D1_FACTORY1
                || *iid == IID_ID2D1_FACTORY2
                || *iid == IID_ID2D1_FACTORY3
        }
        D3d11D2dPayload::D2dDevice2(_) => {
            *iid == IID_ID2D1_DEVICE || *iid == IID_ID2D1_DEVICE1 || *iid == IID_ID2D1_DEVICE2
        }
        D3d11D2dPayload::D2dDeviceContext2(_) => {
            *iid == IID_ID2D1_DEVICE_CONTEXT
                || *iid == IID_ID2D1_DEVICE_CONTEXT1
                || *iid == IID_ID2D1_DEVICE_CONTEXT2
        }
        D3d11D2dPayload::D2dSolidColorBrush(_) => *iid == IID_ID2D1_SOLID_COLOR_BRUSH,
        D3d11D2dPayload::D2dBitmap1(_) => *iid == IID_ID2D1_BITMAP || *iid == IID_ID2D1_BITMAP1,
        D3d11D2dPayload::DWriteFactory => *iid == IID_IDWRITE_FACTORY,
        D3d11D2dPayload::DWriteTextFormat(_) => *iid == IID_IDWRITE_TEXT_FORMAT,
    }
}

unsafe fn d11_qi_impl(
    this: *mut D3d11D2dComObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return if ppv.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    let Some(obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let iid = ptr::read_unaligned(riid);
    if supports_d11_iid(&obj.payload, &iid) {
        if add_ref_saturating(&obj.ref_count) == 0 {
            return E_INVALIDARG;
        }
        ptr::write_unaligned(ppv, this.cast());
        return S_OK;
    }

    // Interface tear-offs sharing the underlying D3D11On12 device or wrapped resource state.
    let tear_off = match &obj.payload {
        D3d11D2dPayload::D3d11Device(shared)
        | D3d11D2dPayload::D3d11On12Device(shared)
        | D3d11D2dPayload::DxgiDevice(shared) => {
            if iid == IID_ID3D11_DEVICE {
                Some(D3d11D2dPayload::D3d11Device(Arc::clone(shared)))
            } else if iid == IID_ID3D11_ON_12_DEVICE {
                Some(D3d11D2dPayload::D3d11On12Device(Arc::clone(shared)))
            } else if iid == IID_IDXGI_DEVICE
                || iid == IID_IDXGI_DEVICE1
                || iid == IID_IDXGI_DEVICE2
                || iid == IID_IDXGI_DEVICE3
            {
                Some(D3d11D2dPayload::DxgiDevice(Arc::clone(shared)))
            } else {
                None
            }
        }
        D3d11D2dPayload::D3d11WrappedResource(w) | D3d11D2dPayload::DxgiSurface(w) => {
            if iid == IID_ID3D11_RESOURCE || iid == IID_ID3D11_TEXTURE2D {
                Some(D3d11D2dPayload::D3d11WrappedResource(Arc::clone(w)))
            } else if iid == IID_IDXGI_SURFACE
                || iid == IID_IDXGI_SURFACE1
                || iid == IID_IDXGI_SURFACE2
            {
                Some(D3d11D2dPayload::DxgiSurface(Arc::clone(w)))
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(payload) = tear_off {
        ptr::write_unaligned(ppv, alloc_d11_com(payload).cast());
        return S_OK;
    }
    E_NOINTERFACE
}

unsafe fn d11_add_ref_impl(this: *mut D3d11D2dComObject) -> u32 {
    let Some(obj) = valid_d11_obj(this) else {
        return 0;
    };
    add_ref_saturating(&obj.ref_count)
}

unsafe fn d11_release_impl(this: *mut D3d11D2dComObject) -> u32 {
    let next = {
        let Some(obj) = valid_d11_obj(this) else {
            return 0;
        };
        let mut cur = obj.ref_count.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return 0;
            }
            let next = cur - 1;
            match obj.ref_count.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break next,
                Err(observed) => cur = observed,
            }
        }
    };
    if next == 0 {
        let removed = live_d11_d2d_objects()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(this as usize));
        if removed {
            let mut boxed = Box::from_raw(this);
            boxed.magic = 0;
            drop(boxed);
        }
    }
    next
}

unsafe fn d11_stub_hr_impl(_this: *mut D3d11D2dComObject) -> i32 {
    S_OK
}
unsafe fn d11_stub_notimpl_impl(_this: *mut D3d11D2dComObject) -> i32 {
    E_NOTIMPL
}
unsafe fn d11_stub_zero_impl(_this: *mut D3d11D2dComObject) -> u32 {
    0
}
unsafe fn d11_stub_void_impl(_this: *mut D3d11D2dComObject) {}

d11_com_fn!(d11_qi(this: *mut D3d11D2dComObject, r: *const Guid, p: *mut *mut c_void) -> i32 => d11_qi_impl);
d11_com_fn!(d11_ar(this: *mut D3d11D2dComObject) -> u32 => d11_add_ref_impl);
d11_com_fn!(d11_rl(this: *mut D3d11D2dComObject) -> u32 => d11_release_impl);
d11_com_fn!(d11_s_hr(this: *mut D3d11D2dComObject) -> i32 => d11_stub_hr_impl);
d11_com_fn!(d11_s_ni(this: *mut D3d11D2dComObject) -> i32 => d11_stub_notimpl_impl);
d11_com_fn!(d11_s_z(this: *mut D3d11D2dComObject) -> u32 => d11_stub_zero_impl);
d11_com_fn!(d11_s_vd(this: *mut D3d11D2dComObject) => d11_stub_void_impl);

// ---- ID3D11On12Device & ID3D11DeviceContext ----

unsafe fn d3d11on12_create_wrapped_resource_impl(
    this: *mut D3d11D2dComObject,
    p_resource12: *mut GuestComObject,
    _p_flags11: *const [u32; 2],
    in_state: u32,
    out_state: u32,
    riid: *const Guid,
    pp_resource11: *mut *mut D3d11D2dComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource11) {
        return if pp_resource11.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_resource11, ptr::null_mut());
    let Some(obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    let shared = match &obj.payload {
        D3d11D2dPayload::D3d11On12Device(s) => Arc::clone(s),
        _ => return E_INVALIDARG,
    };
    let Some(res12) = valid_com_obj(p_resource12) else {
        return E_INVALIDARG;
    };
    let iid = if riid.is_null() {
        IID_ID3D11_RESOURCE
    } else if is_valid_ptr(riid) {
        ptr::read_unaligned(riid)
    } else {
        return E_INVALIDARG;
    };
    let wrapped = Arc::new(WrappedResourceState {
        res_id: res12.object_id(),
        in_state,
        out_state,
    });
    let out_obj =
        if iid == IID_IDXGI_SURFACE || iid == IID_IDXGI_SURFACE1 || iid == IID_IDXGI_SURFACE2 {
            alloc_d11_com(D3d11D2dPayload::DxgiSurface(wrapped))
        } else if iid == IID_IUNKNOWN || iid == IID_ID3D11_RESOURCE || iid == IID_ID3D11_TEXTURE2D {
            alloc_d11_com(D3d11D2dPayload::D3d11WrappedResource(wrapped))
        } else {
            return E_NOINTERFACE;
        };
    ptr::write_unaligned(pp_resource11, out_obj);
    shared
        .bridge
        .recorder_record_d11("ID3D11On12Device::CreateWrappedResource");
    S_OK
}

unsafe fn d3d11on12_release_wrapped_resources_impl(
    this: *mut D3d11D2dComObject,
    pp_resources: *const *mut D3d11D2dComObject,
    num_resources: u32,
) {
    let Some(obj) = valid_d11_obj(this) else {
        return;
    };
    let D3d11D2dPayload::D3d11On12Device(shared) = &obj.payload else {
        return;
    };
    let count = (num_resources as usize).min(64);
    if count == 0 || !is_valid_slice_range(pp_resources, count) {
        return;
    }
    let mut pending = shared
        .pending
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for i in 0..count {
        if pending.transitions.len() >= MAX_PENDING_D2D_TRANSITIONS {
            break;
        }
        let res_ptr = ptr::read_unaligned(pp_resources.add(i));
        if let Some(w_obj) = valid_d11_obj(res_ptr) {
            if let D3d11D2dPayload::D3d11WrappedResource(w) | D3d11D2dPayload::DxgiSurface(w) =
                &w_obj.payload
            {
                pending
                    .transitions
                    .push((w.res_id, w.in_state, w.out_state));
            }
        }
    }
}

unsafe fn d3d11on12_acquire_wrapped_resources_impl(
    _this: *mut D3d11D2dComObject,
    _pp_resources: *const *mut D3d11D2dComObject,
    _num_resources: u32,
) {
}

unsafe fn d3d11_ctx_flush_impl(this: *mut D3d11D2dComObject) {
    let Some(obj) = valid_d11_obj(this) else {
        return;
    };
    let D3d11D2dPayload::D3d11DeviceContext(shared) = &obj.payload else {
        return;
    };
    let (transitions, clears) = {
        let mut p = shared
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            std::mem::take(&mut p.transitions),
            std::mem::take(&mut p.clears),
        )
    };
    shared
        .bridge
        .submit_d2d_flush(shared.primary_queue_id, &transitions, &clears);
    shared
        .bridge
        .recorder_record_d11("ID3D11DeviceContext::Flush");
}

d11_com_fn!(d11on12_create_wrapped(this: *mut D3d11D2dComObject, r: *mut GuestComObject, f: *const [u32; 2], ins: u32, outs: u32, iid: *const Guid, pp: *mut *mut D3d11D2dComObject) -> i32 => d3d11on12_create_wrapped_resource_impl);
d11_com_fn!(d11on12_release_wrapped(this: *mut D3d11D2dComObject, pp: *const *mut D3d11D2dComObject, n: u32) => d3d11on12_release_wrapped_resources_impl);
d11_com_fn!(d11on12_acquire_wrapped(this: *mut D3d11D2dComObject, pp: *const *mut D3d11D2dComObject, n: u32) => d3d11on12_acquire_wrapped_resources_impl);
d11_com_fn!(d11_ctx_flush(this: *mut D3d11D2dComObject) => d3d11_ctx_flush_impl);

// ---- Direct2D & DirectWrite ----

unsafe fn d2d_factory_create_device_impl(
    this: *mut D3d11D2dComObject,
    p_dxgi_device: *mut D3d11D2dComObject,
    pp_d2d_device: *mut *mut D3d11D2dComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_d2d_device) {
        return if pp_d2d_device.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_d2d_device, ptr::null_mut());
    let Some(fac_obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if !matches!(fac_obj.payload, D3d11D2dPayload::D2dFactory3) {
        return E_INVALIDARG;
    }
    let Some(dxgi_obj) = valid_d11_obj(p_dxgi_device) else {
        return E_INVALIDARG;
    };
    let shared = match &dxgi_obj.payload {
        D3d11D2dPayload::DxgiDevice(s)
        | D3d11D2dPayload::D3d11On12Device(s)
        | D3d11D2dPayload::D3d11Device(s) => Arc::clone(s),
        _ => return E_INVALIDARG,
    };
    ptr::write_unaligned(
        pp_d2d_device,
        alloc_d11_com(D3d11D2dPayload::D2dDevice2(shared)),
    );
    S_OK
}

unsafe fn d2d_device_create_context_impl(
    this: *mut D3d11D2dComObject,
    _options: u32,
    pp_context: *mut *mut D3d11D2dComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_context) {
        return if pp_context.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_context, ptr::null_mut());
    let Some(dev_obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    let D3d11D2dPayload::D2dDevice2(shared) = &dev_obj.payload else {
        return E_INVALIDARG;
    };
    let state = Arc::new(Mutex::new(D2dDeviceContextState {
        shared: Some(Arc::clone(shared)),
        target_res_id: None,
        text_aa_mode: 2,
    }));
    ptr::write_unaligned(
        pp_context,
        alloc_d11_com(D3d11D2dPayload::D2dDeviceContext2(state)),
    );
    S_OK
}

unsafe fn d2d_dc_create_solid_color_brush_impl(
    this: *mut D3d11D2dComObject,
    color: *const [f32; 4],
    _brush_props: *const c_void,
    pp_brush: *mut *mut D3d11D2dComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_brush) {
        return if pp_brush.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_brush, ptr::null_mut());
    let Some(dc_obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if !matches!(dc_obj.payload, D3d11D2dPayload::D2dDeviceContext2(_)) {
        return E_INVALIDARG;
    }
    let col = if color.is_null() {
        [1.0, 1.0, 1.0, 1.0]
    } else if is_valid_ptr(color) {
        sanitize_color4(ptr::read_unaligned(color))
    } else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(
        pp_brush,
        alloc_d11_com(D3d11D2dPayload::D2dSolidColorBrush(Arc::new(Mutex::new(
            col,
        )))),
    );
    S_OK
}

unsafe fn d2d_dc_create_bitmap_from_dxgi_surface_impl(
    this: *mut D3d11D2dComObject,
    surface: *mut D3d11D2dComObject,
    _props: *const c_void,
    pp_bitmap: *mut *mut D3d11D2dComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_bitmap) {
        return if pp_bitmap.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_bitmap, ptr::null_mut());
    let Some(dc_obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if !matches!(dc_obj.payload, D3d11D2dPayload::D2dDeviceContext2(_)) {
        return E_INVALIDARG;
    }
    let Some(surf_obj) = valid_d11_obj(surface) else {
        return E_INVALIDARG;
    };
    let res_id = match &surf_obj.payload {
        D3d11D2dPayload::DxgiSurface(w) | D3d11D2dPayload::D3d11WrappedResource(w) => w.res_id,
        _ => return E_INVALIDARG,
    };
    ptr::write_unaligned(
        pp_bitmap,
        alloc_d11_com(D3d11D2dPayload::D2dBitmap1(Arc::new(D2dBitmapState {
            res_id,
        }))),
    );
    S_OK
}

unsafe fn d2d_dc_set_target_impl(this: *mut D3d11D2dComObject, image: *mut D3d11D2dComObject) {
    let Some(dc_obj) = valid_d11_obj(this) else {
        return;
    };
    let D3d11D2dPayload::D2dDeviceContext2(st) = &dc_obj.payload else {
        return;
    };
    let target_id = valid_d11_obj(image).and_then(|img| match &img.payload {
        D3d11D2dPayload::D2dBitmap1(bmp) => Some(bmp.res_id),
        _ => None,
    });
    st.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .target_res_id = target_id;
}

unsafe fn d2d_dc_set_text_aa_mode_impl(this: *mut D3d11D2dComObject, mode: u32) {
    let Some(dc_obj) = valid_d11_obj(this) else {
        return;
    };
    if let D3d11D2dPayload::D2dDeviceContext2(st) = &dc_obj.payload {
        st.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .text_aa_mode = mode;
    }
}

unsafe fn d2d_dc_clear_impl(this: *mut D3d11D2dComObject, color: *const [f32; 4]) {
    let Some(dc_obj) = valid_d11_obj(this) else {
        return;
    };
    let D3d11D2dPayload::D2dDeviceContext2(st_lock) = &dc_obj.payload else {
        return;
    };
    let (shared, target_id) = {
        let st = st_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (st.shared.clone(), st.target_res_id)
    };
    let (Some(shared), Some(res_id)) = (shared, target_id) else {
        return;
    };
    let col = if color.is_null() {
        [0.0, 0.0, 0.0, 0.0]
    } else if is_valid_ptr(color) {
        sanitize_color4(ptr::read_unaligned(color))
    } else {
        return;
    };
    let mut pending = shared
        .pending
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if pending.clears.len() < MAX_PENDING_D2D_CLEARS {
        pending.clears.push((res_id, col, Vec::new()));
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn d2d_dc_draw_text_impl(
    this: *mut D3d11D2dComObject,
    string_ptr: *const u16,
    string_len: u32,
    text_format: *mut D3d11D2dComObject,
    layout_rect: *const [f32; 4],
    default_fill_brush: *mut D3d11D2dComObject,
    _options: u32,
    _measuring_mode: u32,
) {
    let clamped_len = (string_len as usize).min(4096);
    if clamped_len == 0
        || !is_valid_slice_range(string_ptr, clamped_len)
        || !is_valid_ptr(layout_rect)
    {
        return;
    }
    let Some(dc_obj) = valid_d11_obj(this) else {
        return;
    };
    let D3d11D2dPayload::D2dDeviceContext2(st_lock) = &dc_obj.payload else {
        return;
    };
    let (shared, target_id) = {
        let st = st_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (st.shared.clone(), st.target_res_id)
    };
    let (Some(shared), Some(res_id)) = (shared, target_id) else {
        return;
    };
    let mut u16_buf = Vec::with_capacity(clamped_len);
    for i in 0..clamped_len {
        u16_buf.push(ptr::read_unaligned(string_ptr.add(i)));
    }
    let text = String::from_utf16_lossy(&u16_buf);
    let rect = ptr::read_unaligned(layout_rect);
    let brush_color = valid_d11_obj(default_fill_brush)
        .and_then(|b| match &b.payload {
            D3d11D2dPayload::D2dSolidColorBrush(c) => {
                Some(*c.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
            }
            _ => None,
        })
        .unwrap_or([1.0, 1.0, 1.0, 1.0]);
    let fmt_state = valid_d11_obj(text_format)
        .and_then(|f| match &f.payload {
            D3d11D2dPayload::DWriteTextFormat(tf) => {
                Some(*tf.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
            }
            _ => None,
        })
        .unwrap_or_default();
    let (tex_w, tex_h, _) = shared
        .bridge
        .resource_dimensions_and_format(res_id)
        .unwrap_or((1280, 720, 28));
    let glyph_rects = rasterize_text_rects(&text, rect, fmt_state, tex_w, tex_h);
    if !glyph_rects.is_empty() {
        let mut pending = shared
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pending.clears.len() < MAX_PENDING_D2D_CLEARS {
            pending.clears.push((res_id, brush_color, glyph_rects));
        }
    }
}

unsafe fn d2d_dc_end_draw_impl(
    this: *mut D3d11D2dComObject,
    tag1: *mut u64,
    tag2: *mut u64,
) -> i32 {
    let Some(dc_obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if !matches!(dc_obj.payload, D3d11D2dPayload::D2dDeviceContext2(_)) {
        return E_INVALIDARG;
    }
    if !tag1.is_null() {
        if !is_valid_mut_ptr(tag1) {
            return E_POINTER;
        }
        ptr::write_unaligned(tag1, 0);
    }
    if !tag2.is_null() {
        if !is_valid_mut_ptr(tag2) {
            return E_POINTER;
        }
        ptr::write_unaligned(tag2, 0);
    }
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn dwrite_create_text_format_impl(
    this: *mut D3d11D2dComObject,
    _font_family: *const u16,
    _font_collection: *mut c_void,
    _font_weight: u32,
    _font_style: u32,
    _font_stretch: u32,
    font_size: f32,
    _locale_name: *const u16,
    pp_text_format: *mut *mut D3d11D2dComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_text_format) {
        return if pp_text_format.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_text_format, ptr::null_mut());
    let Some(fac_obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if !matches!(fac_obj.payload, D3d11D2dPayload::DWriteFactory) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(
        pp_text_format,
        alloc_d11_com(D3d11D2dPayload::DWriteTextFormat(Arc::new(Mutex::new(
            TextFormatState {
                font_size: if font_size.is_finite() && font_size > 1.0 {
                    font_size.min(512.0)
                } else {
                    16.0
                },
                text_align: 0,
                para_align: 0,
            },
        )))),
    );
    S_OK
}

unsafe fn dwrite_tf_set_text_align_impl(this: *mut D3d11D2dComObject, align: u32) -> i32 {
    let Some(obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if let D3d11D2dPayload::DWriteTextFormat(tf) = &obj.payload {
        tf.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .text_align = align;
    }
    S_OK
}

unsafe fn dwrite_tf_set_para_align_impl(this: *mut D3d11D2dComObject, align: u32) -> i32 {
    let Some(obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if let D3d11D2dPayload::DWriteTextFormat(tf) = &obj.payload {
        tf.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .para_align = align;
    }
    S_OK
}

d11_com_fn!(d2d_factory_create_dev(this: *mut D3d11D2dComObject, dxgi: *mut D3d11D2dComObject, pp: *mut *mut D3d11D2dComObject) -> i32 => d2d_factory_create_device_impl);
d11_com_fn!(d2d_device_create_dc(this: *mut D3d11D2dComObject, opts: u32, pp: *mut *mut D3d11D2dComObject) -> i32 => d2d_device_create_context_impl);
d11_com_fn!(d2d_dc_create_brush(this: *mut D3d11D2dComObject, col: *const [f32; 4], pr: *const c_void, pp: *mut *mut D3d11D2dComObject) -> i32 => d2d_dc_create_solid_color_brush_impl);
d11_com_fn!(d2d_dc_draw_text(this: *mut D3d11D2dComObject, s: *const u16, l: u32, tf: *mut D3d11D2dComObject, r: *const [f32; 4], b: *mut D3d11D2dComObject, opts: u32, mm: u32) => d2d_dc_draw_text_impl);
d11_com_fn!(d2d_dc_set_aa(this: *mut D3d11D2dComObject, mode: u32) => d2d_dc_set_text_aa_mode_impl);
d11_com_fn!(d2d_dc_clear(this: *mut D3d11D2dComObject, col: *const [f32; 4]) => d2d_dc_clear_impl);
d11_com_fn!(d2d_dc_end_draw(this: *mut D3d11D2dComObject, t1: *mut u64, t2: *mut u64) -> i32 => d2d_dc_end_draw_impl);
d11_com_fn!(d2d_dc_create_bmp(this: *mut D3d11D2dComObject, surf: *mut D3d11D2dComObject, pr: *const c_void, pp: *mut *mut D3d11D2dComObject) -> i32 => d2d_dc_create_bitmap_from_dxgi_surface_impl);
d11_com_fn!(d2d_dc_set_target(this: *mut D3d11D2dComObject, img: *mut D3d11D2dComObject) => d2d_dc_set_target_impl);
d11_com_fn!(dwrite_create_tf(this: *mut D3d11D2dComObject, fam: *const u16, fc: *mut c_void, w: u32, st: u32, strc: u32, sz: f32, loc: *const u16, pp: *mut *mut D3d11D2dComObject) -> i32 => dwrite_create_text_format_impl);
d11_com_fn!(dwrite_tf_text_align(this: *mut D3d11D2dComObject, a: u32) -> i32 => dwrite_tf_set_text_align_impl);
d11_com_fn!(dwrite_tf_para_align(this: *mut D3d11D2dComObject, a: u32) -> i32 => dwrite_tf_set_para_align_impl);

// ---- Exported Entrypoints ----

/// HLE implementation of `d3d11.dll!D3D11On12CreateDevice`.
///
/// # Safety
/// Pointer parameters must either be null or point to valid guest memory / COM objects matching the
/// Win64 `D3D11On12CreateDevice` ABI.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_d3d11on12_create_device(
    p_device: *mut GuestComObject,
    _flags: u32,
    _p_feature_levels: *const u32,
    _feature_levels: u32,
    pp_command_queues: *const *mut GuestComObject,
    num_queues: u32,
    _node_mask: u32,
    pp_device: *mut *mut D3d11D2dComObject,
    pp_immediate_context: *mut *mut D3d11D2dComObject,
    p_chosen_feature_level: *mut u32,
) -> i32 {
    d3d11on12_create_device_core(
        p_device,
        pp_command_queues,
        num_queues,
        pp_device,
        pp_immediate_context,
        p_chosen_feature_level,
    )
}

/// HLE implementation of `d3d11.dll!D3D11On12CreateDevice`.
///
/// # Safety
/// Pointer parameters must either be null or point to valid guest memory / COM objects matching the
/// `D3D11On12CreateDevice` ABI.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_d3d11on12_create_device(
    p_device: *mut GuestComObject,
    _flags: u32,
    _p_feature_levels: *const u32,
    _feature_levels: u32,
    pp_command_queues: *const *mut GuestComObject,
    num_queues: u32,
    _node_mask: u32,
    pp_device: *mut *mut D3d11D2dComObject,
    pp_immediate_context: *mut *mut D3d11D2dComObject,
    p_chosen_feature_level: *mut u32,
) -> i32 {
    d3d11on12_create_device_core(
        p_device,
        pp_command_queues,
        num_queues,
        pp_device,
        pp_immediate_context,
        p_chosen_feature_level,
    )
}

unsafe fn d3d11on12_create_device_core(
    p_device: *mut GuestComObject,
    pp_command_queues: *const *mut GuestComObject,
    num_queues: u32,
    pp_device: *mut *mut D3d11D2dComObject,
    pp_immediate_context: *mut *mut D3d11D2dComObject,
    p_chosen_feature_level: *mut u32,
) -> i32 {
    if !pp_device.is_null() {
        if !is_valid_mut_ptr(pp_device) {
            return E_POINTER;
        }
        ptr::write_unaligned(pp_device, ptr::null_mut());
    }
    if !pp_immediate_context.is_null() {
        if !is_valid_mut_ptr(pp_immediate_context) {
            return E_POINTER;
        }
        ptr::write_unaligned(pp_immediate_context, ptr::null_mut());
    }
    if !p_chosen_feature_level.is_null() && !is_valid_mut_ptr(p_chosen_feature_level) {
        return E_POINTER;
    }
    let Some(dev12) = valid_com_obj(p_device) else {
        return E_INVALIDARG;
    };
    if num_queues == 0 || !is_valid_slice_range(pp_command_queues, 1) {
        return E_INVALIDARG;
    }
    let first_q = ptr::read_unaligned(pp_command_queues);
    let primary_queue_id = valid_com_obj(first_q).map_or(1, GuestComObject::object_id);
    let shared = Arc::new(D3d11On12Shared {
        bridge: Arc::clone(dev12.com_bridge()),
        primary_queue_id,
        pending: Mutex::new(PendingD2dOps::default()),
    });
    if !pp_device.is_null() {
        ptr::write_unaligned(
            pp_device,
            alloc_d11_com(D3d11D2dPayload::D3d11Device(Arc::clone(&shared))),
        );
    }
    if !pp_immediate_context.is_null() {
        ptr::write_unaligned(
            pp_immediate_context,
            alloc_d11_com(D3d11D2dPayload::D3d11DeviceContext(Arc::clone(&shared))),
        );
    }
    if !p_chosen_feature_level.is_null() {
        ptr::write_unaligned(p_chosen_feature_level, D3D_FEATURE_LEVEL_11_1);
    }
    shared.bridge.recorder.record_hle_call(
        "d3d11.dll",
        "D3D11On12CreateDevice",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d2d1_create_factory_core(
    riid: *const Guid,
    pp_factory: *mut *mut D3d11D2dComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_factory) {
        return if pp_factory.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_factory, ptr::null_mut());
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_d11_iid(&D3d11D2dPayload::D2dFactory3, &iid) {
            return E_NOINTERFACE;
        }
    }
    ptr::write_unaligned(pp_factory, alloc_d11_com(D3d11D2dPayload::D2dFactory3));
    S_OK
}

/// HLE implementation of `d2d1.dll!D2D1CreateFactory`.
///
/// # Safety
/// `pp_factory` must be non-null and writable; optional `riid`/`p_factory_options` pointers must be
/// valid if non-null.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_d2d1_create_factory(
    _factory_type: u32,
    riid: *const Guid,
    _p_factory_options: *const c_void,
    pp_factory: *mut *mut D3d11D2dComObject,
) -> i32 {
    d2d1_create_factory_core(riid, pp_factory)
}

/// HLE implementation of `d2d1.dll!D2D1CreateFactory`.
///
/// # Safety
/// `pp_factory` must be non-null and writable; optional `riid`/`p_factory_options` pointers must be
/// valid if non-null.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_d2d1_create_factory(
    _factory_type: u32,
    riid: *const Guid,
    _p_factory_options: *const c_void,
    pp_factory: *mut *mut D3d11D2dComObject,
) -> i32 {
    d2d1_create_factory_core(riid, pp_factory)
}

unsafe fn dwrite_create_factory_core(
    riid: *const Guid,
    pp_factory: *mut *mut D3d11D2dComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_factory) {
        return if pp_factory.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_factory, ptr::null_mut());
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_d11_iid(&D3d11D2dPayload::DWriteFactory, &iid) {
            return E_NOINTERFACE;
        }
    }
    ptr::write_unaligned(pp_factory, alloc_d11_com(D3d11D2dPayload::DWriteFactory));
    S_OK
}

/// HLE implementation of `DWrite.dll!DWriteCreateFactory`.
///
/// # Safety
/// `pp_factory` must be non-null and writable; optional `riid` must point to a valid `GUID` if
/// non-null.
#[cfg(target_arch = "x86_64")]
pub unsafe extern "win64" fn hle_dwrite_create_factory(
    _factory_type: u32,
    riid: *const Guid,
    pp_factory: *mut *mut D3d11D2dComObject,
) -> i32 {
    dwrite_create_factory_core(riid, pp_factory)
}

/// HLE implementation of `DWrite.dll!DWriteCreateFactory`.
///
/// # Safety
/// `pp_factory` must be non-null and writable; optional `riid` must point to a valid `GUID` if
/// non-null.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "system" fn hle_dwrite_create_factory(
    _factory_type: u32,
    riid: *const Guid,
    pp_factory: *mut *mut D3d11D2dComObject,
) -> i32 {
    dwrite_create_factory_core(riid, pp_factory)
}

trait RecorderD11Ext {
    fn recorder_record_d11(&self, sym: &str);
}

impl RecorderD11Ext for D3D12ComBridge {
    fn recorder_record_d11(&self, sym: &str) {
        self.recorder
            .record_hle_call("d3d11.dll", sym, HleCallDisposition::Handled);
    }
}

// ---- Minimal Built-in 5x7 ASCII Glyph Rasterizer ----

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        ',' => [0, 0, 0, 0, 0b00100, 0b00100, 0b01000],
        ':' => [0, 0b01100, 0b01100, 0, 0b01100, 0b01100, 0],
        ';' => [0, 0b01100, 0b01100, 0, 0b01100, 0b00100, 0b01000],
        '-' | '\u{2013}' | '\u{2014}' | '\u{2212}' => [0, 0, 0, 0b11111, 0, 0, 0],
        '\'' | '\u{2018}' | '\u{2019}' => [0b00100, 0b00100, 0b01000, 0, 0, 0, 0],
        '"' | '\u{201C}' | '\u{201D}' => [0b01010, 0b01010, 0b10100, 0, 0, 0, 0],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        '=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        ']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        '_' => [0, 0, 0, 0, 0, 0, 0b11111],
        '%' => [
            0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011,
        ],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        '?' => [0b01110, 0b10001, 0b00010, 0b00100, 0b00100, 0, 0b00100],
        '~' => [0, 0b01000, 0b10101, 0b00010, 0, 0, 0],
        '*' => [0, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0],
        '<' => [0, 0b00010, 0b00100, 0b01000, 0b00100, 0b00010, 0],
        '>' => [0, 0b01000, 0b00100, 0b00010, 0b00100, 0b01000, 0],
        '#' => [0, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0],
        '&' => [
            0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101,
        ],
        '|' => [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        '\\' => [0b10000, 0b01000, 0b00100, 0b00100, 0b00010, 0b00001, 0],
        ' ' | '\t' | '\r' | '\u{00A0}' => [0; 7],
        _ => [0b01110, 0b10001, 0b10101, 0b10001, 0b01110, 0, 0],
    }
}

fn rasterize_text_rects(
    text: &str,
    rect: [f32; 4],
    fmt: TextFormatState,
    tex_w: u32,
    tex_h: u32,
) -> Vec<[i32; 4]> {
    if tex_w == 0 || tex_h == 0 || rect.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let scale = if fmt.font_size.is_finite() {
        (fmt.font_size / 8.0).round().clamp(1.0, 4.0) as i64
    } else {
        2i64
    };
    let adv_x = 6 * scale;
    let line_h = 9 * scale;
    let clamp_coord = |v: f32| -> i64 { (v.round().clamp(-1_000_000.0, 1_000_000.0)) as i64 };
    let box_x0 = clamp_coord(rect[0]);
    let box_y0 = clamp_coord(rect[1]);
    let box_x1 = clamp_coord(rect[2]).max(box_x0 + adv_x);
    let box_y1 = clamp_coord(rect[3]).max(box_y0 + line_h);
    let max_cols = ((box_x1 - box_x0) / adv_x).clamp(1, 4096) as usize;

    let mut lines = Vec::<String>::new();
    for raw_line in text.split('\n') {
        let trimmed = raw_line.trim_end_matches('\r');
        let chars: Vec<char> = trimmed.chars().collect();
        if chars.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut start = 0usize;
        while start < chars.len() {
            let end = (start + max_cols).min(chars.len());
            lines.push(chars[start..end].iter().collect());
            start = end;
        }
    }

    let total_h = (lines.len() as i64).saturating_mul(line_h);
    let mut cur_y = match fmt.para_align {
        1 => box_y1.saturating_sub(total_h),
        2 => box_y0.saturating_add((box_y1 - box_y0).saturating_sub(total_h) / 2),
        _ => box_y0,
    }
    .max(box_y0);

    let mut rects = Vec::new();
    let iw = i64::from(tex_w.min(i32::MAX as u32));
    let ih = i64::from(tex_h.min(i32::MAX as u32));
    'outer: for line in &lines {
        if cur_y >= ih || cur_y + 7 * scale <= 0 {
            cur_y = cur_y.saturating_add(line_h);
            continue;
        }
        let line_w = (line.chars().count() as i64).saturating_mul(adv_x);
        let start_x = match fmt.text_align {
            1 => box_x1.saturating_sub(line_w),
            2 => box_x0.saturating_add((box_x1 - box_x0).saturating_sub(line_w) / 2),
            _ => box_x0,
        };
        for (ci, ch) in line.chars().enumerate() {
            let gx = start_x.saturating_add((ci as i64).saturating_mul(adv_x));
            if gx >= iw || gx + 5 * scale <= 0 {
                continue;
            }
            let bits = glyph_5x7(ch);
            for (row, &mask) in bits.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                let py = cur_y.saturating_add((row as i64).saturating_mul(scale));
                if py >= ih || py + scale <= 0 {
                    continue;
                }
                let mut col = 0usize;
                while col < 5 {
                    if ((mask >> (4 - col)) & 1) == 0 {
                        col += 1;
                        continue;
                    }
                    let run_start = col;
                    while col < 5 && ((mask >> (4 - col)) & 1) != 0 {
                        col += 1;
                    }
                    let x0 = gx
                        .saturating_add((run_start as i64).saturating_mul(scale))
                        .clamp(0, iw) as i32;
                    let x1 = gx
                        .saturating_add((col as i64).saturating_mul(scale))
                        .clamp(i64::from(x0), iw) as i32;
                    let y0 = py.clamp(0, ih) as i32;
                    let y1 = py.saturating_add(scale).clamp(i64::from(y0), ih) as i32;
                    if x1 > x0 && y1 > y0 {
                        rects.push([x0, y0, x1, y1]);
                        if rects.len() >= MAX_D2D_GLYPH_RECTS {
                            break 'outer;
                        }
                    }
                }
            }
        }
        cur_y = cur_y.saturating_add(line_h);
    }
    rects
}

// ---- VTable Definitions ----

#[repr(transparent)]
struct D11VTable<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for D11VTable<N> {}

const fn qi() -> *const c_void {
    d11_qi as *const () as *const c_void
}
const fn ar() -> *const c_void {
    d11_ar as *const () as *const c_void
}
const fn rl() -> *const c_void {
    d11_rl as *const () as *const c_void
}
const fn s_hr() -> *const c_void {
    d11_s_hr as *const () as *const c_void
}
const fn s_ni() -> *const c_void {
    d11_s_ni as *const () as *const c_void
}
const fn s_z() -> *const c_void {
    d11_s_z as *const () as *const c_void
}
const fn s_vd() -> *const c_void {
    d11_s_vd as *const () as *const c_void
}

static VTBL_D3D11_DEVICE: D11VTable<43> = D11VTable([
    qi(),
    ar(),
    rl(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_ni(),
    s_vd(),
    s_z(),
    s_hr(),
    s_hr(),
    s_vd(),
    s_hr(),
]);

static VTBL_D3D11_ON_12_DEVICE: D11VTable<6> = D11VTable([
    qi(),
    ar(),
    rl(),
    d11on12_create_wrapped as *const () as *const c_void, // 3: CreateWrappedResource
    d11on12_release_wrapped as *const () as *const c_void, // 4: ReleaseWrappedResources
    d11on12_acquire_wrapped as *const () as *const c_void, // 5: AcquireWrappedResources
]);

unsafe fn dxgi_on12_get_parent_impl(
    this: *mut D3d11D2dComObject,
    riid: *const Guid,
    pp_parent: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_parent) {
        return if pp_parent.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_parent, ptr::null_mut());
    let Some(obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(riid) {
        return E_INVALIDARG;
    }
    let D3d11D2dPayload::DxgiDevice(ref shared) = obj.payload else {
        return E_INVALIDARG;
    };
    let iid = ptr::read_unaligned(riid);
    if iid == IID_IUNKNOWN
        || iid == IID_IDXGI_OBJECT
        || iid == crate::d3d12_com::IID_IDXGI_ADAPTER
        || iid == crate::d3d12_com::IID_IDXGI_ADAPTER1
        || iid == crate::d3d12_com::IID_IDXGI_ADAPTER2
        || iid == crate::d3d12_com::IID_IDXGI_ADAPTER3
        || iid == crate::d3d12_com::IID_IDXGI_ADAPTER4
    {
        ptr::write_unaligned(pp_parent, shared.bridge.alloc_dxgi_adapter(1).cast());
        return S_OK;
    }
    E_NOINTERFACE
}

unsafe fn dxgi_on12_get_adapter_impl(
    this: *mut D3d11D2dComObject,
    pp_adapter: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_adapter) {
        return if pp_adapter.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    ptr::write_unaligned(pp_adapter, ptr::null_mut());
    let Some(obj) = valid_d11_obj(this) else {
        return E_INVALIDARG;
    };
    let D3d11D2dPayload::DxgiDevice(ref shared) = obj.payload else {
        return E_INVALIDARG;
    };
    ptr::write_unaligned(pp_adapter, shared.bridge.alloc_dxgi_adapter(1).cast());
    S_OK
}

d11_com_fn!(dxgi_on12_get_parent(this: *mut D3d11D2dComObject, riid: *const Guid, pp: *mut *mut c_void) -> i32 => dxgi_on12_get_parent_impl);
d11_com_fn!(dxgi_on12_get_adapter(this: *mut D3d11D2dComObject, pp: *mut *mut c_void) -> i32 => dxgi_on12_get_adapter_impl);

static VTBL_DXGI_DEVICE: D11VTable<18> = D11VTable([
    qi(),
    ar(),
    rl(),
    s_hr(),
    s_hr(),
    s_hr(),
    dxgi_on12_get_parent as *const () as *const c_void, // 6: GetParent
    dxgi_on12_get_adapter as *const () as *const c_void, // 7: GetAdapter
    s_ni(),                                             // 8: CreateSurface
    s_hr(),                                             // 9: QueryResourceResidency
    s_hr(),                                             // 10: SetGPUThreadPriority
    s_hr(),                                             // 11: GetGPUThreadPriority
    s_hr(),                                             // 12: IDXGIDevice1::SetMaximumFrameLatency
    s_hr(),                                             // 13: IDXGIDevice1::GetMaximumFrameLatency
    s_hr(),                                             // 14: IDXGIDevice2::OfferResources
    s_hr(),                                             // 15: IDXGIDevice2::ReclaimResources
    s_hr(),                                             // 16: IDXGIDevice2::EnqueueSetEvent
    s_vd(),                                             // 17: IDXGIDevice3::Trim
]);

static VTBL_D3D11_DEVICE_CONTEXT: D11VTable<115> = {
    let mut t = [s_vd(); 115];
    t[0] = qi();
    t[1] = ar();
    t[2] = rl();
    t[3] = s_vd();
    t[4] = s_hr();
    t[5] = s_hr();
    t[6] = s_hr();
    t[111] = d11_ctx_flush as *const () as *const c_void; // 111: ID3D11DeviceContext::Flush
    D11VTable(t)
};

static VTBL_D3D11_RESOURCE: D11VTable<10> = D11VTable([
    qi(),
    ar(),
    rl(),
    s_vd(),
    s_hr(),
    s_hr(),
    s_hr(), // 0..6: ID3D11DeviceChild
    s_vd(),
    s_vd(),
    s_z(), // 7..9: ID3D11Resource
]);

static VTBL_DXGI_SURFACE: D11VTable<14> = D11VTable([
    qi(),
    ar(),
    rl(),
    s_hr(),
    s_hr(),
    s_hr(),
    s_ni(), // 0..6: IDXGIObject
    s_ni(), // 7: GetDevice
    s_hr(), // 8: GetDesc
    s_ni(), // 9: Map
    s_hr(), // 10: Unmap
    s_ni(), // 11: IDXGISurface1::GetDC
    s_ni(), // 12: IDXGISurface1::ReleaseDC
    s_ni(), // 13: IDXGISurface2::GetResource
]);

static VTBL_ID2D1_FACTORY3: D11VTable<29> = {
    let mut t = [s_ni(); 29];
    t[0] = qi();
    t[1] = ar();
    t[2] = rl();
    t[3] = s_hr(); // ReloadSystemMetrics
    t[17] = d2d_factory_create_dev as *const () as *const c_void; // ID2D1Factory1::CreateDevice
    t[27] = d2d_factory_create_dev as *const () as *const c_void; // ID2D1Factory2::CreateDevice
    t[28] = d2d_factory_create_dev as *const () as *const c_void; // ID2D1Factory3::CreateDevice
    D11VTable(t)
};

static VTBL_ID2D1_DEVICE2: D11VTable<15> = {
    let mut t = [s_ni(); 15];
    t[0] = qi();
    t[1] = ar();
    t[2] = rl();
    t[3] = s_vd(); // GetFactory
    t[4] = d2d_device_create_dc as *const () as *const c_void; // ID2D1Device::CreateDeviceContext
    t[11] = d2d_device_create_dc as *const () as *const c_void; // ID2D1Device1::CreateDeviceContext
    t[12] = d2d_device_create_dc as *const () as *const c_void; // ID2D1Device2::CreateDeviceContext
    t[13] = s_vd(); // FlushDeviceContexts
    D11VTable(t)
};

static VTBL_ID2D1_DEVICE_CONTEXT2: D11VTable<106> = {
    let mut t = [s_vd(); 106];
    t[0] = qi();
    t[1] = ar();
    t[2] = rl();
    t[4] = s_ni(); // CreateBitmap
    t[5] = s_ni(); // CreateBitmapFromWicBitmap
    t[8] = d2d_dc_create_brush as *const () as *const c_void; // 8: CreateSolidColorBrush
    t[27] = d2d_dc_draw_text as *const () as *const c_void; // 27: DrawText
    t[34] = d2d_dc_set_aa as *const () as *const c_void; // 34: SetTextAntialiasMode
    t[47] = d2d_dc_clear as *const () as *const c_void; // 47: Clear
    t[48] = s_vd(); // 48: BeginDraw
    t[49] = d2d_dc_end_draw as *const () as *const c_void; // 49: EndDraw
    t[62] = d2d_dc_create_bmp as *const () as *const c_void; // 62: CreateBitmapFromDxgiSurface
    t[74] = d2d_dc_set_target as *const () as *const c_void; // 74: SetTarget
                                                             // ID2D1DeviceContext2 (slots 95..105)
    t[95] = s_ni(); // CreateInk
    t[96] = s_ni(); // CreateInkStyle
    t[97] = s_ni(); // CreateGradientMesh
    t[98] = s_ni(); // CreateImageSourceFromWic
    t[99] = s_ni(); // CreateLookupTable3D
    t[100] = s_ni(); // CreateImageSourceFromDxgi
    t[101] = s_ni(); // GetGradientMeshWorldBounds
    t[102] = s_vd(); // DrawInk
    t[103] = s_vd(); // DrawGradientMesh
    t[104] = s_vd(); // DrawGdiMetafile
    t[105] = s_ni(); // CreateTransformedImageSource
    D11VTable(t)
};

static VTBL_ID2D1_SOLID_COLOR_BRUSH: D11VTable<10> = D11VTable([
    qi(),
    ar(),
    rl(),
    s_vd(),
    s_vd(),
    s_vd(),
    s_z(),
    s_vd(),
    s_vd(),
    s_z(),
]);

static VTBL_ID2D1_BITMAP1: D11VTable<16> = D11VTable([
    qi(),
    ar(),
    rl(),
    s_vd(), // 3: GetFactory
    s_z(),  // 4: GetSize
    s_z(),  // 5: GetPixelSize
    s_z(),  // 6: GetPixelFormat
    s_vd(), // 7: GetDpi
    s_hr(), // 8: CopyFromBitmap
    s_hr(), // 9: CopyFromRenderTarget
    s_hr(), // 10: CopyFromMemory
    s_vd(), // 11: GetColorContext
    s_z(),  // 12: GetOptions
    s_hr(), // 13: GetSurface
    s_ni(), // 14: Map
    s_hr(), // 15: Unmap
]);

static VTBL_IDWRITE_FACTORY: D11VTable<24> = {
    let mut t = [s_ni(); 24];
    t[0] = qi();
    t[1] = ar();
    t[2] = rl();
    t[15] = dwrite_create_tf as *const () as *const c_void; // 15: CreateTextFormat
    D11VTable(t)
};

static VTBL_IDWRITE_TEXT_FORMAT: D11VTable<28> = {
    let mut t = [s_hr(); 28];
    t[0] = qi();
    t[1] = ar();
    t[2] = rl();
    t[3] = dwrite_tf_text_align as *const () as *const c_void; // 3: SetTextAlignment
    t[4] = dwrite_tf_para_align as *const () as *const c_void; // 4: SetParagraphAlignment
    D11VTable(t)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12_com::{
        D3d12CommandQueueDesc, D3d12HeapProperties, D3d12ResourceDesc,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_RENDER_TARGET, DXGI_FORMAT_R8G8B8A8_UNORM, IID_ID3D12_COMMAND_QUEUE,
        IID_ID3D12_RESOURCE,
    };
    use crate::runtime::SimulatedRhiDevice;
    use al_core::{FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_rhi::GraphicsDevice;

    #[cfg(target_arch = "x86_64")]
    unsafe fn vslot<T: Copy>(obj: *mut D3d11D2dComObject, index: usize) -> T {
        let p = *(*obj).lp_vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn vslot<T: Copy>(obj: *mut D3d11D2dComObject, index: usize) -> T {
        let p = *(*obj).lp_vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn vslot12<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
        let p = *(*obj).lp_vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn vslot12<T: Copy>(obj: *mut GuestComObject, index: usize) -> T {
        let p = *(*obj).lp_vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    #[cfg(target_arch = "x86_64")]
    type AbiQi =
        unsafe extern "win64" fn(*mut D3d11D2dComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiQi =
        unsafe extern "system" fn(*mut D3d11D2dComObject, *const Guid, *mut *mut c_void) -> i32;
    #[cfg(target_arch = "x86_64")]
    type AbiRel = unsafe extern "win64" fn(*mut D3d11D2dComObject) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type AbiRel = unsafe extern "system" fn(*mut D3d11D2dComObject) -> u32;

    #[test]
    fn d3d11on12_d2d_dwrite_wrapped_ui_lifecycle_and_glyph_rasterization_work() {
        let sim = SimulatedRhiDevice::vulkan_baseline("Entry55D2D", 8 * 1024 * 1024 * 1024);
        let bridge = D3D12ComBridge::new(
            sim.capabilities().clone(),
            sim.query_memory_budget().unwrap(),
            None,
            None,
            FlightRecorder::new(ProvenanceMetadata::new(
                "hle-entry55-d2d",
                "AnotherLayer",
                "dev",
                HostCpuFeatures::default(),
                false,
                RunKind::SyntheticUnitHarness,
            )),
        )
        .expect("bridge");
        unsafe {
            let dev12 = bridge.create_d3d12_device();
            #[cfg(target_arch = "x86_64")]
            type AbiCreateQ = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateQ = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiCreateRes = unsafe extern "win64" fn(
                *mut GuestComObject,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateRes = unsafe extern "system" fn(
                *mut GuestComObject,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut GuestComObject,
            ) -> i32;
            #[cfg(target_arch = "x86_64")]
            type AbiRel12 = unsafe extern "win64" fn(*mut GuestComObject) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRel12 = unsafe extern "system" fn(*mut GuestComObject) -> u32;

            let f_q: AbiCreateQ = vslot12(dev12, 8);
            let mut q12 = ptr::null_mut();
            let qd = D3d12CommandQueueDesc::default();
            assert_eq!(f_q(dev12, &qd, &IID_ID3D12_COMMAND_QUEUE, &mut q12), S_OK);

            let f_res: AbiCreateRes = vslot12(dev12, 27);
            let hp = D3d12HeapProperties {
                kind: 1,
                ..Default::default()
            };
            let rd = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 640,
                height: 360,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                flags: 1,
                ..Default::default()
            };
            let mut ui_rt = ptr::null_mut();
            assert_eq!(
                f_res(
                    dev12,
                    &hp,
                    0,
                    &rd,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut ui_rt
                ),
                S_OK
            );
            let q_arr = [q12];
            let mut dev11 = ptr::null_mut();
            let mut ctx11 = ptr::null_mut();
            let mut fl = 0u32;
            assert_eq!(
                hle_d3d11on12_create_device(
                    dev12,
                    0,
                    ptr::null(),
                    0,
                    q_arr.as_ptr(),
                    1,
                    0,
                    &mut dev11,
                    &mut ctx11,
                    &mut fl,
                ),
                S_OK
            );
            assert_eq!(fl, D3D_FEATURE_LEVEL_11_1);

            let f_qi: AbiQi = vslot(dev11, 0);
            let mut on12_void = ptr::null_mut();
            assert_eq!(f_qi(dev11, &IID_ID3D11_ON_12_DEVICE, &mut on12_void), S_OK);
            let on12 = on12_void.cast::<D3d11D2dComObject>();

            let mut dxgi_void = ptr::null_mut();
            let on12_qi: AbiQi = vslot(on12, 0);
            assert_eq!(on12_qi(on12, &IID_IDXGI_DEVICE, &mut dxgi_void), S_OK);
            let dxgi_dev = dxgi_void.cast::<D3d11D2dComObject>();

            let mut d2d_fac = ptr::null_mut();
            assert_eq!(
                hle_d2d1_create_factory(0, &IID_ID2D1_FACTORY3, ptr::null(), &mut d2d_fac),
                S_OK
            );
            let mut d2d_dev = ptr::null_mut();
            #[cfg(target_arch = "x86_64")]
            type AbiCreateDev = unsafe extern "win64" fn(
                *mut D3d11D2dComObject,
                *mut D3d11D2dComObject,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateDev = unsafe extern "system" fn(
                *mut D3d11D2dComObject,
                *mut D3d11D2dComObject,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            let f_cd: AbiCreateDev = vslot(d2d_fac, 28);
            assert_eq!(f_cd(d2d_fac, dxgi_dev, &mut d2d_dev), S_OK);

            let mut d2d_dc = ptr::null_mut();
            #[cfg(target_arch = "x86_64")]
            type AbiCreateDc = unsafe extern "win64" fn(
                *mut D3d11D2dComObject,
                u32,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateDc = unsafe extern "system" fn(
                *mut D3d11D2dComObject,
                u32,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            let f_dc: AbiCreateDc = vslot(d2d_dev, 12);
            assert_eq!(f_dc(d2d_dev, 0, &mut d2d_dc), S_OK);

            let mut wrapped_res = ptr::null_mut();
            #[cfg(target_arch = "x86_64")]
            type AbiWrap = unsafe extern "win64" fn(
                *mut D3d11D2dComObject,
                *mut GuestComObject,
                *const [u32; 2],
                u32,
                u32,
                *const Guid,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiWrap = unsafe extern "system" fn(
                *mut D3d11D2dComObject,
                *mut GuestComObject,
                *const [u32; 2],
                u32,
                u32,
                *const Guid,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            let f_wrap: AbiWrap = vslot(on12, 3);
            let flags11 = [0x20u32, 0];
            assert_eq!(
                f_wrap(
                    on12,
                    ui_rt,
                    &flags11,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    &IID_ID3D11_RESOURCE,
                    &mut wrapped_res,
                ),
                S_OK
            );
            let w_qi: AbiQi = vslot(wrapped_res, 0);
            let mut surf_void = ptr::null_mut();
            assert_eq!(w_qi(wrapped_res, &IID_IDXGI_SURFACE, &mut surf_void), S_OK);
            let surf = surf_void.cast::<D3d11D2dComObject>();

            let mut bmp = ptr::null_mut();
            #[cfg(target_arch = "x86_64")]
            type AbiBmp = unsafe extern "win64" fn(
                *mut D3d11D2dComObject,
                *mut D3d11D2dComObject,
                *const c_void,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiBmp = unsafe extern "system" fn(
                *mut D3d11D2dComObject,
                *mut D3d11D2dComObject,
                *const c_void,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            let f_bmp: AbiBmp = vslot(d2d_dc, 62);
            assert_eq!(f_bmp(d2d_dc, surf, ptr::null(), &mut bmp), S_OK);

            let mut dw_fac = ptr::null_mut();
            assert_eq!(
                hle_dwrite_create_factory(0, &IID_IDWRITE_FACTORY, &mut dw_fac),
                S_OK
            );
            let mut tf = ptr::null_mut();
            let fam: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
            let loc: Vec<u16> = "en-us\0".encode_utf16().collect();
            #[cfg(target_arch = "x86_64")]
            type AbiCreateTf = unsafe extern "win64" fn(
                *mut D3d11D2dComObject,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiCreateTf = unsafe extern "system" fn(
                *mut D3d11D2dComObject,
                *const u16,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                *const u16,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            let f_tf: AbiCreateTf = vslot(dw_fac, 15);
            assert_eq!(
                f_tf(
                    dw_fac,
                    fam.as_ptr(),
                    ptr::null_mut(),
                    400,
                    0,
                    5,
                    16.0,
                    loc.as_ptr(),
                    &mut tf
                ),
                S_OK
            );

            let mut brush = ptr::null_mut();
            #[cfg(target_arch = "x86_64")]
            type AbiBrush = unsafe extern "win64" fn(
                *mut D3d11D2dComObject,
                *const [f32; 4],
                *const c_void,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            #[cfg(not(target_arch = "x86_64"))]
            type AbiBrush = unsafe extern "system" fn(
                *mut D3d11D2dComObject,
                *const [f32; 4],
                *const c_void,
                *mut *mut D3d11D2dComObject,
            ) -> i32;
            let f_br: AbiBrush = vslot(d2d_dc, 8);
            let white = [1.0f32, 1.0, 1.0, 1.0];
            assert_eq!(f_br(d2d_dc, &white, ptr::null(), &mut brush), S_OK);

            #[cfg(target_arch = "x86_64")]
            type AbiSetTgt =
                unsafe extern "win64" fn(*mut D3d11D2dComObject, *mut D3d11D2dComObject);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiSetTgt =
                unsafe extern "system" fn(*mut D3d11D2dComObject, *mut D3d11D2dComObject);
            let f_set_tgt: AbiSetTgt = vslot(d2d_dc, 74);
            f_set_tgt(d2d_dc, bmp);

            let txt: Vec<u16> = "HDR OK".encode_utf16().collect();
            let lrect = [8.0f32, 8.0, 300.0, 100.0];
            #[cfg(target_arch = "x86_64")]
            type AbiDrawText = unsafe extern "win64" fn(
                *mut D3d11D2dComObject,
                *const u16,
                u32,
                *mut D3d11D2dComObject,
                *const [f32; 4],
                *mut D3d11D2dComObject,
                u32,
                u32,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiDrawText = unsafe extern "system" fn(
                *mut D3d11D2dComObject,
                *const u16,
                u32,
                *mut D3d11D2dComObject,
                *const [f32; 4],
                *mut D3d11D2dComObject,
                u32,
                u32,
            );
            let f_dt: AbiDrawText = vslot(d2d_dc, 27);
            f_dt(
                d2d_dc,
                txt.as_ptr(),
                txt.len() as u32,
                tf,
                &lrect,
                brush,
                0,
                0,
            );

            #[cfg(target_arch = "x86_64")]
            type AbiRelWrap = unsafe extern "win64" fn(
                *mut D3d11D2dComObject,
                *const *mut D3d11D2dComObject,
                u32,
            );
            #[cfg(not(target_arch = "x86_64"))]
            type AbiRelWrap = unsafe extern "system" fn(
                *mut D3d11D2dComObject,
                *const *mut D3d11D2dComObject,
                u32,
            );
            let f_rw: AbiRelWrap = vslot(on12, 4);
            let w_arr = [wrapped_res];
            f_rw(on12, w_arr.as_ptr(), 1);

            #[cfg(target_arch = "x86_64")]
            type AbiFlush = unsafe extern "win64" fn(*mut D3d11D2dComObject);
            #[cfg(not(target_arch = "x86_64"))]
            type AbiFlush = unsafe extern "system" fn(*mut D3d11D2dComObject);
            let f_flush: AbiFlush = vslot(ctx11, 111);
            f_flush(ctx11);

            let f_rel11: AbiRel = vslot(dev11, 2);
            for o in [
                brush,
                tf,
                dw_fac,
                bmp,
                surf,
                wrapped_res,
                d2d_dc,
                d2d_dev,
                d2d_fac,
                dxgi_dev,
                on12,
                ctx11,
                dev11,
            ] {
                f_rel11(o);
            }
            let f_rel12: AbiRel12 = vslot12(dev12, 2);
            for o in [ui_rt, q12, dev12] {
                f_rel12(o);
            }
        }
        assert_eq!(bridge.leaked_com_object_count(), 0);
    }
}
