//! Binary Win64 D3D12 Agility SDK (`D3D12GetInterface`, `ID3D12SDKConfiguration`,
//! `ID3D12SDKConfiguration1`), debug/experimental feature probes, and root-signature
//! deserializer (`D3D12CreateRootSignatureDeserializer`,
//! `D3D12CreateVersionedRootSignatureDeserializer`) shims.
//!
//! Written from public Microsoft Direct3D 12 headers and DXBC `RTS0` specifications.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-d3d12getinterface
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-d3d12createrootsignaturedeserializer

use crate::d3d12_com::{Guid, E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_IUNKNOWN, S_OK};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

/// COM `CLASS_E_CLASSNOTAVAILABLE` (`0x80040111`).
pub const CLASS_E_CLASSNOTAVAILABLE: i32 = 0x8004_0111u32 as i32;

/// `D3D_ROOT_SIGNATURE_VERSION_1_0` (`1`).
pub const D3D_ROOT_SIGNATURE_VERSION_1_0: u32 = 1;
/// `D3D_ROOT_SIGNATURE_VERSION_1_1` (`2`).
pub const D3D_ROOT_SIGNATURE_VERSION_1_1: u32 = 2;

/// Synthetic Agility SDK version constant exported as `D3D12SDKVersion`.
#[no_mangle]
pub static D3D12_AGILITY_SDK_VERSION: u32 = 614;

/// `CLSID_D3D12SDKConfiguration` (`{7cda6aca-a03e-49c8-9458-0334d20e07ce}`).
pub const CLSID_D3D12_SDK_CONFIGURATION: Guid = Guid::new(
    0x7cda_6aca,
    0xa03e,
    0x49c8,
    [0x94, 0x58, 0x03, 0x34, 0xd2, 0x0e, 0x07, 0xce],
);

/// `CLSID_D3D12Debug` (`{f2352aeb-dd84-49fe-b97b-a9dcfdcc1b4f}`).
pub const CLSID_D3D12_DEBUG: Guid = Guid::new(
    0xf235_2aeb,
    0xdd84,
    0x49fe,
    [0xb9, 0x7b, 0xa9, 0xdc, 0xfd, 0xcc, 0x1b, 0x4f],
);

/// `IID_ID3D12SDKConfiguration` (`{e9eb5314-33aa-42b2-a718-d77f58b1f1c7}`).
pub const IID_ID3D12_SDK_CONFIGURATION: Guid = Guid::new(
    0xe9eb_5314,
    0x33aa,
    0x42b2,
    [0xa7, 0x18, 0xd7, 0x7f, 0x58, 0xb1, 0xf1, 0xc7],
);

/// `IID_ID3D12SDKConfiguration1` (`{8aaf9303-ad25-48b9-9a57-d9c37e009d9f}`).
pub const IID_ID3D12_SDK_CONFIGURATION1: Guid = Guid::new(
    0x8aaf_9303,
    0xad25,
    0x48b9,
    [0x9a, 0x57, 0xd9, 0xc3, 0x7e, 0x00, 0x9d, 0x9f],
);

/// `IID_ID3D12RootSignatureDeserializer` (`{34ab647b-3cc8-46ac-841b-c0965645c046}`).
pub const IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER: Guid = Guid::new(
    0x34ab_647b,
    0x3cc8,
    0x46ac,
    [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
);

/// `IID_ID3D12VersionedRootSignatureDeserializer` (`{7f91ce67-090c-4bb7-b78e-ed8ff2e31da0}`).
pub const IID_ID3D12_VERSIONED_ROOT_SIGNATURE_DESERIALIZER: Guid = Guid::new(
    0x7f91_ce67,
    0x090c,
    0x4bb7,
    [0xb7, 0x8e, 0xed, 0x8f, 0xf2, 0xe3, 0x1d, 0xa0],
);

const SDK_CONFIG_MAGIC: u64 = 0x414C_5344_4B43_0001;
const DESERIALIZER_MAGIC: u64 = 0x414C_5253_4445_0002;
const MAX_GUEST_USER_ADDR: usize = 0x0000_7FFF_FFFF_FFFF;
const MAX_AGILITY_SDK_PATH_BYTES: usize = 1_024;
const MAX_EXPERIMENTAL_FEATURES: u32 = 64;
const MAX_DXBC_CHUNKS: usize = 64;
const MAX_ROOT_SIG_PARAMS: usize = 128;
const MAX_ROOT_SIG_RANGES: usize = 128;
const MAX_ROOT_SIG_SAMPLERS: usize = 128;

#[inline]
fn is_valid_guest_addr(addr: usize) -> bool {
    (0x10000..=MAX_GUEST_USER_ADDR).contains(&addr)
}

#[inline]
fn is_valid_ptr<T>(ptr: *const T) -> bool {
    is_valid_guest_addr(ptr as usize)
}

#[inline]
fn is_valid_mut_ptr<T>(ptr: *mut T) -> bool {
    is_valid_guest_addr(ptr as usize)
}

#[inline]
fn saturating_add_ref(ref_count: &AtomicU32) -> u32 {
    let mut cur = ref_count.load(Ordering::Relaxed);
    loop {
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match ref_count.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

#[inline]
fn checked_sub_ref(ref_count: &AtomicU32) -> Option<u32> {
    let mut cur = ref_count.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return None;
        }
        let next = cur - 1;
        match ref_count.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(next),
            Err(actual) => cur = actual,
        }
    }
}

static CONFIGURED_SDK_STATE: OnceLock<Mutex<Option<(u32, String)>>> = OnceLock::new();

fn sdk_state_lock() -> &'static Mutex<Option<(u32, String)>> {
    CONFIGURED_SDK_STATE.get_or_init(|| Mutex::new(None))
}

/// Returns the most recent `(SDKVersion, SDKPath)` supplied via `ID3D12SDKConfiguration::SetSDKVersion`.
#[must_use]
pub fn configured_sdk_version() -> Option<(u32, String)> {
    sdk_state_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

macro_rules! agility_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI D3D12 export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Direct3D 12 contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI D3D12 export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Direct3D 12 contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

macro_rules! agility_com_fn {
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

unsafe fn read_guid_safe(ptr: *const Guid) -> Option<Guid> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    // SAFETY: Caller supplies a valid 16-byte GUID pointer.
    Some(unsafe { ptr::read_unaligned(ptr) })
}

unsafe fn read_cstr_safe(ptr: *const u8, max_len: usize) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_len {
        // SAFETY: Caller supplies a NUL-terminated ANSI/UTF-8 string pointer.
        let b = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

// ---- ID3D12SDKConfiguration / ID3D12SDKConfiguration1 ----

#[repr(C)]
struct SdkConfigComObject {
    lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
}

unsafe fn valid_sdk_config<'a>(ptr: *mut SdkConfigComObject) -> Option<&'a SdkConfigComObject> {
    if !is_valid_mut_ptr(ptr) || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: `ptr` is non-null, canonical, aligned, and verified against the magic tag.
    let obj = unsafe { &*ptr };
    if obj.magic == SDK_CONFIG_MAGIC {
        Some(obj)
    } else {
        None
    }
}

unsafe fn sdk_config_qi_impl(
    this: *mut SdkConfigComObject,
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
    // SAFETY: `ppv` was verified non-null and canonical.
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_sdk_config(this) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_safe(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN
        || iid == IID_ID3D12_SDK_CONFIGURATION
        || iid == IID_ID3D12_SDK_CONFIGURATION1
    {
        let _ = saturating_add_ref(&obj.ref_count);
        // SAFETY: `ppv` is valid for writing a pointer.
        unsafe { ptr::write_unaligned(ppv, this.cast::<c_void>()) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe fn sdk_config_add_ref_impl(this: *mut SdkConfigComObject) -> u32 {
    let Some(obj) = (unsafe { valid_sdk_config(this) }) else {
        return 0;
    };
    saturating_add_ref(&obj.ref_count)
}

unsafe fn sdk_config_release_impl(this: *mut SdkConfigComObject) -> u32 {
    let Some(obj) = (unsafe { valid_sdk_config(this) }) else {
        return 0;
    };
    match checked_sub_ref(&obj.ref_count) {
        Some(0) => {
            // SAFETY: Refcount reached zero; `this` was allocated via `Box::into_raw`.
            unsafe {
                (*this).magic = 0;
                drop(Box::from_raw(this));
            }
            0
        }
        Some(remaining) => remaining,
        None => 0,
    }
}

unsafe fn sdk_config_set_sdk_version_impl(
    this: *mut SdkConfigComObject,
    sdk_version: u32,
    sdk_path: *const u8,
) -> i32 {
    if unsafe { valid_sdk_config(this) }.is_none() {
        return E_INVALIDARG;
    }
    if sdk_version == 0 {
        return E_INVALIDARG;
    }
    let path = if sdk_path.is_null() {
        String::new()
    } else {
        let Some(p) = (unsafe { read_cstr_safe(sdk_path, MAX_AGILITY_SDK_PATH_BYTES) }) else {
            return E_INVALIDARG;
        };
        p
    };
    *sdk_state_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((sdk_version, path));
    S_OK
}

unsafe fn sdk_config_create_device_factory_impl(
    _this: *mut SdkConfigComObject,
    _sdk_version: u32,
    _sdk_path: *const u8,
    _riid: *const Guid,
    ppv_factory: *mut *mut c_void,
) -> i32 {
    if !ppv_factory.is_null() {
        if !is_valid_mut_ptr(ppv_factory) {
            return E_INVALIDARG;
        }
        // SAFETY: Caller passed a writable canonical pointer slot.
        unsafe { ptr::write_unaligned(ppv_factory, ptr::null_mut()) };
    }
    // Returning E_NOINTERFACE signals engines to fall back to `D3D12CreateDevice`.
    E_NOINTERFACE
}

unsafe fn sdk_config_free_unused_sdks_impl(_this: *mut SdkConfigComObject) {}

agility_com_fn!(sdk_config_qi(this: *mut SdkConfigComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => sdk_config_qi_impl);
agility_com_fn!(sdk_config_add_ref(this: *mut SdkConfigComObject) -> u32 => sdk_config_add_ref_impl);
agility_com_fn!(sdk_config_release(this: *mut SdkConfigComObject) -> u32 => sdk_config_release_impl);
agility_com_fn!(sdk_config_set_sdk_version(this: *mut SdkConfigComObject, sdk_version: u32, sdk_path: *const u8) -> i32 => sdk_config_set_sdk_version_impl);
agility_com_fn!(sdk_config_create_device_factory(this: *mut SdkConfigComObject, sdk_version: u32, sdk_path: *const u8, riid: *const Guid, ppv_factory: *mut *mut c_void) -> i32 => sdk_config_create_device_factory_impl);
agility_com_fn!(sdk_config_free_unused_sdks(this: *mut SdkConfigComObject) => sdk_config_free_unused_sdks_impl);

#[repr(transparent)]
struct SyncVtbl<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for SyncVtbl<N> {}

static VTBL_SDK_CONFIG1: SyncVtbl<6> = SyncVtbl([
    sdk_config_qi as *const c_void,
    sdk_config_add_ref as *const c_void,
    sdk_config_release as *const c_void,
    sdk_config_set_sdk_version as *const c_void,
    sdk_config_create_device_factory as *const c_void,
    sdk_config_free_unused_sdks as *const c_void,
]);

// ---- Root Signature C Structs & Deserializer ----

/// `D3D12_DESCRIPTOR_RANGE` (v1.0).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12DescriptorRange {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_DESCRIPTOR_RANGE1` (v1.1).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12DescriptorRange1 {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_ROOT_DESCRIPTOR_TABLE` (v1.0).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12RootDescriptorTable {
    pub num_descriptor_ranges: u32,
    pub p_descriptor_ranges: *const D3d12DescriptorRange,
}

/// `D3D12_ROOT_DESCRIPTOR_TABLE1` (v1.1).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12RootDescriptorTable1 {
    pub num_descriptor_ranges: u32,
    pub p_descriptor_ranges: *const D3d12DescriptorRange1,
}

/// `D3D12_ROOT_CONSTANTS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12RootConstants {
    pub shader_register: u32,
    pub register_space: u32,
    pub num_32bit_values: u32,
}

/// `D3D12_ROOT_DESCRIPTOR` (v1.0).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12RootDescriptor {
    pub shader_register: u32,
    pub register_space: u32,
}

/// `D3D12_ROOT_DESCRIPTOR1` (v1.1).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3d12RootDescriptor1 {
    pub shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
}

/// Union payload of `D3D12_ROOT_PARAMETER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12RootParameterUnion {
    pub descriptor_table: D3d12RootDescriptorTable,
    pub constants: D3d12RootConstants,
    pub descriptor: D3d12RootDescriptor,
}

/// `D3D12_ROOT_PARAMETER` (v1.0).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootParameter {
    pub parameter_type: u32,
    pub inner: D3d12RootParameterUnion,
    pub shader_visibility: u32,
}

/// Union payload of `D3D12_ROOT_PARAMETER1`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12RootParameter1Union {
    pub descriptor_table: D3d12RootDescriptorTable1,
    pub constants: D3d12RootConstants,
    pub descriptor: D3d12RootDescriptor1,
}

/// `D3D12_ROOT_PARAMETER1` (v1.1).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12RootParameter1 {
    pub parameter_type: u32,
    pub inner: D3d12RootParameter1Union,
    pub shader_visibility: u32,
}

/// `D3D12_STATIC_SAMPLER_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct D3d12StaticSamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

/// `D3D12_ROOT_SIGNATURE_DESC` (v1.0).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12RootSignatureDesc {
    pub num_parameters: u32,
    pub p_parameters: *const D3d12RootParameter,
    pub num_static_samplers: u32,
    pub p_static_samplers: *const D3d12StaticSamplerDesc,
    pub flags: u32,
}

/// `D3D12_ROOT_SIGNATURE_DESC1` (v1.1).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12RootSignatureDesc1 {
    pub num_parameters: u32,
    pub p_parameters: *const D3d12RootParameter1,
    pub num_static_samplers: u32,
    pub p_static_samplers: *const D3d12StaticSamplerDesc,
    pub flags: u32,
}

/// Union payload of `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12VersionedRootSignatureUnion {
    pub desc_1_0: D3d12RootSignatureDesc,
    pub desc_1_1: D3d12RootSignatureDesc1,
}

/// `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12VersionedRootSignatureDesc {
    pub version: u32,
    pub inner: D3d12VersionedRootSignatureUnion,
}

const _: () = assert!(size_of::<D3d12DescriptorRange>() == 20);
const _: () = assert!(size_of::<D3d12DescriptorRange1>() == 24);
const _: () = assert!(size_of::<D3d12RootDescriptorTable>() == 16);
const _: () = assert!(size_of::<D3d12RootDescriptorTable1>() == 16);
const _: () = assert!(size_of::<D3d12RootConstants>() == 12);
const _: () = assert!(size_of::<D3d12RootDescriptor>() == 8);
const _: () = assert!(size_of::<D3d12RootDescriptor1>() == 12);
const _: () = assert!(size_of::<D3d12RootParameter>() == 32);
const _: () = assert!(size_of::<D3d12RootParameter1>() == 32);
const _: () = assert!(size_of::<D3d12StaticSamplerDesc>() == 52);
const _: () = assert!(size_of::<D3d12RootSignatureDesc>() == 40);
const _: () = assert!(size_of::<D3d12RootSignatureDesc1>() == 40);
const _: () = assert!(size_of::<D3d12VersionedRootSignatureDesc>() == 48);

#[derive(Debug, Clone)]
enum DecodedParam {
    Table {
        ranges: Vec<D3d12DescriptorRange1>,
        visibility: u32,
    },
    Constants {
        shader_reg: u32,
        reg_space: u32,
        num_32bit_values: u32,
        visibility: u32,
    },
    Descriptor {
        kind: u32,
        shader_reg: u32,
        reg_space: u32,
        flags: u32,
        visibility: u32,
    },
}

#[derive(Debug, Clone)]
struct DecodedRootSig {
    native_version: u32,
    flags: u32,
    params: Vec<DecodedParam>,
    static_samplers: Vec<D3d12StaticSamplerDesc>,
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_bits(read_u32_le(bytes, off)?))
}

fn decode_dxbc_rts0_payload(container: &[u8]) -> Option<DecodedRootSig> {
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return None;
    }
    let num_chunks = read_u32_le(container, 28)? as usize;
    if num_chunks > MAX_DXBC_CHUNKS {
        return None;
    }
    let mut rts_payload: Option<&[u8]> = None;
    for i in 0..num_chunks {
        let chunk_off = read_u32_le(container, 32 + i * 4)? as usize;
        if chunk_off.checked_add(8)? > container.len() {
            return None;
        }
        if &container[chunk_off..chunk_off + 4] == b"RTS0" {
            let sz = read_u32_le(container, chunk_off.checked_add(4)?)? as usize;
            let start = chunk_off.checked_add(8)?;
            let end = start.checked_add(sz)?;
            rts_payload = container.get(start..end);
            break;
        }
    }
    let r = rts_payload?;
    if r.len() < 24 {
        return None;
    }
    let version = read_u32_le(r, 0)?;
    if version != D3D_ROOT_SIGNATURE_VERSION_1_0 && version != D3D_ROOT_SIGNATURE_VERSION_1_1 {
        return None;
    }
    let num_params = read_u32_le(r, 4)? as usize;
    if num_params > MAX_ROOT_SIG_PARAMS {
        return None;
    }
    let params_off = read_u32_le(r, 8)? as usize;
    let num_samplers = read_u32_le(r, 12)? as usize;
    if num_samplers > MAX_ROOT_SIG_SAMPLERS {
        return None;
    }
    let samplers_off = read_u32_le(r, 16)? as usize;
    let flags = read_u32_le(r, 20)?;

    let mut params = Vec::with_capacity(num_params);
    for i in 0..num_params {
        let p_off = params_off.checked_add(i.checked_mul(12)?)?;
        let kind = read_u32_le(r, p_off)?;
        let visibility = read_u32_le(r, p_off.checked_add(4)?)?;
        let payload_off = read_u32_le(r, p_off.checked_add(8)?)? as usize;
        match kind {
            0 => {
                let nr = read_u32_le(r, payload_off)? as usize;
                if nr > MAX_ROOT_SIG_RANGES {
                    return None;
                }
                let ro = read_u32_le(r, payload_off.checked_add(4)?)? as usize;
                let stride = if version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
                    24usize
                } else {
                    20usize
                };
                let mut ranges = Vec::with_capacity(nr);
                for j in 0..nr {
                    let item_off = ro.checked_add(j.checked_mul(stride)?)?;
                    let range_type = read_u32_le(r, item_off)?;
                    let num_descriptors = read_u32_le(r, item_off.checked_add(4)?)?;
                    let base_shader_register = read_u32_le(r, item_off.checked_add(8)?)?;
                    let register_space = read_u32_le(r, item_off.checked_add(12)?)?;
                    let (range_flags, offset_in_table) =
                        if version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
                            (
                                read_u32_le(r, item_off.checked_add(16)?)?,
                                read_u32_le(r, item_off.checked_add(20)?)?,
                            )
                        } else {
                            (0, read_u32_le(r, item_off.checked_add(16)?)?)
                        };
                    ranges.push(D3d12DescriptorRange1 {
                        range_type,
                        num_descriptors,
                        base_shader_register,
                        register_space,
                        flags: range_flags,
                        offset_in_descriptors_from_table_start: offset_in_table,
                    });
                }
                params.push(DecodedParam::Table { ranges, visibility });
            }
            1 => {
                let shader_reg = read_u32_le(r, payload_off)?;
                let reg_space = read_u32_le(r, payload_off.checked_add(4)?)?;
                let num_32bit_values = read_u32_le(r, payload_off.checked_add(8)?)?;
                params.push(DecodedParam::Constants {
                    shader_reg,
                    reg_space,
                    num_32bit_values,
                    visibility,
                });
            }
            2..=4 => {
                let shader_reg = read_u32_le(r, payload_off)?;
                let reg_space = read_u32_le(r, payload_off.checked_add(4)?)?;
                let desc_flags = if version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
                    read_u32_le(r, payload_off.checked_add(8)?)?
                } else {
                    0
                };
                params.push(DecodedParam::Descriptor {
                    kind,
                    shader_reg,
                    reg_space,
                    flags: desc_flags,
                    visibility,
                });
            }
            _ => return None,
        }
    }

    let mut static_samplers = Vec::with_capacity(num_samplers);
    for i in 0..num_samplers {
        let s_off = samplers_off.checked_add(i.checked_mul(52)?)?;
        if s_off.checked_add(52)? > r.len() {
            return None;
        }
        static_samplers.push(D3d12StaticSamplerDesc {
            filter: read_u32_le(r, s_off)?,
            address_u: read_u32_le(r, s_off + 4)?,
            address_v: read_u32_le(r, s_off + 8)?,
            address_w: read_u32_le(r, s_off + 12)?,
            mip_lod_bias: read_f32_le(r, s_off + 16)?,
            max_anisotropy: read_u32_le(r, s_off + 20)?,
            comparison_func: read_u32_le(r, s_off + 24)?,
            border_color: read_u32_le(r, s_off + 28)?,
            min_lod: read_f32_le(r, s_off + 32)?,
            max_lod: read_f32_le(r, s_off + 36)?,
            shader_register: read_u32_le(r, s_off + 40)?,
            register_space: read_u32_le(r, s_off + 44)?,
            shader_visibility: read_u32_le(r, s_off + 48)?,
        });
    }

    Some(DecodedRootSig {
        native_version: version,
        flags,
        params,
        static_samplers,
    })
}

fn decode_alrs_payload(bytes: &[u8]) -> Option<DecodedRootSig> {
    if bytes.len() < 8 || &bytes[0..4] != b"ALRS" {
        return None;
    }
    let mut pos = 4usize;
    let next_u32 = |p: &mut usize| -> Option<u32> {
        let val = read_u32_le(bytes, *p)?;
        *p += 4;
        Some(val)
    };
    let next_f32 = |p: &mut usize| -> Option<f32> { Some(f32::from_bits(next_u32(p)?)) };

    let codec_ver = next_u32(&mut pos)?;
    if codec_ver == 1 {
        return Some(DecodedRootSig {
            native_version: D3D_ROOT_SIGNATURE_VERSION_1_0,
            flags: 0,
            params: Vec::new(),
            static_samplers: Vec::new(),
        });
    }
    if codec_ver != 2 && codec_ver != 3 {
        return None;
    }
    if bytes.len() < 24 {
        return None;
    }
    pos += 8; // id (u64)
    let d3d12_version = next_u32(&mut pos)?.clamp(
        D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D_ROOT_SIGNATURE_VERSION_1_1,
    );
    let num_params = next_u32(&mut pos)? as usize;
    if num_params > MAX_ROOT_SIG_PARAMS {
        return None;
    }
    let mut params = Vec::with_capacity(num_params);
    for _ in 0..num_params {
        let kind = next_u32(&mut pos)?;
        let visibility = if codec_ver >= 3 {
            next_u32(&mut pos)?
        } else {
            0
        };
        match kind {
            0 => {
                let nr = next_u32(&mut pos)? as usize;
                if nr > MAX_ROOT_SIG_RANGES {
                    return None;
                }
                let mut ranges = Vec::with_capacity(nr);
                for _ in 0..nr {
                    ranges.push(D3d12DescriptorRange1 {
                        range_type: next_u32(&mut pos)?,
                        num_descriptors: next_u32(&mut pos)?,
                        base_shader_register: next_u32(&mut pos)?,
                        register_space: next_u32(&mut pos)?,
                        flags: 0,
                        offset_in_descriptors_from_table_start: next_u32(&mut pos)?,
                    });
                }
                params.push(DecodedParam::Table { ranges, visibility });
            }
            1 => {
                params.push(DecodedParam::Constants {
                    shader_reg: next_u32(&mut pos)?,
                    reg_space: next_u32(&mut pos)?,
                    num_32bit_values: next_u32(&mut pos)?,
                    visibility,
                });
            }
            2..=4 => {
                params.push(DecodedParam::Descriptor {
                    kind,
                    shader_reg: next_u32(&mut pos)?,
                    reg_space: next_u32(&mut pos)?,
                    flags: 0,
                    visibility,
                });
            }
            _ => return None,
        }
    }
    let mut static_samplers = Vec::new();
    if pos.checked_add(4).is_some_and(|end| end <= bytes.len()) {
        let ns = next_u32(&mut pos)? as usize;
        if ns > MAX_ROOT_SIG_SAMPLERS {
            return None;
        }
        static_samplers.reserve(ns);
        for _ in 0..ns {
            if pos.checked_add(44).map_or(true, |end| end > bytes.len()) {
                break;
            }
            static_samplers.push(D3d12StaticSamplerDesc {
                filter: next_u32(&mut pos)?,
                address_u: next_u32(&mut pos)?,
                address_v: next_u32(&mut pos)?,
                address_w: next_u32(&mut pos)?,
                mip_lod_bias: next_f32(&mut pos)?,
                max_anisotropy: next_u32(&mut pos)?,
                comparison_func: next_u32(&mut pos)?,
                border_color: 0,
                min_lod: next_f32(&mut pos)?,
                max_lod: next_f32(&mut pos)?,
                shader_register: next_u32(&mut pos)?,
                register_space: next_u32(&mut pos)?,
                shader_visibility: 0,
            });
        }
    }
    Some(DecodedRootSig {
        native_version: d3d12_version,
        flags: 0,
        params,
        static_samplers,
    })
}

fn decode_root_signature_bytes(bytes: &[u8]) -> Option<DecodedRootSig> {
    if bytes.starts_with(b"DXBC") {
        decode_dxbc_rts0_payload(bytes)
    } else if bytes.starts_with(b"ALRS") {
        decode_alrs_payload(bytes)
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeserializerKind {
    Unversioned,
    Versioned,
}

#[repr(C)]
struct RootSigDeserializerComObject {
    lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    kind: DeserializerKind,
    native_version: u32,
    _ranges_v1: Vec<Box<[D3d12DescriptorRange]>>,
    _ranges_v1_1: Vec<Box<[D3d12DescriptorRange1]>>,
    _params_v1: Box<[D3d12RootParameter]>,
    _params_v1_1: Box<[D3d12RootParameter1]>,
    _samplers: Box<[D3d12StaticSamplerDesc]>,
    desc_v1: Box<D3d12RootSignatureDesc>,
    versioned_v1_0: Box<D3d12VersionedRootSignatureDesc>,
    versioned_v1_1: Box<D3d12VersionedRootSignatureDesc>,
}

impl RootSigDeserializerComObject {
    fn from_decoded(decoded: DecodedRootSig, kind: DeserializerKind) -> *mut Self {
        let mut ranges_v1_storage = Vec::new();
        let mut ranges_v1_1_storage = Vec::new();
        let mut params_v1 = Vec::with_capacity(decoded.params.len());
        let mut params_v1_1 = Vec::with_capacity(decoded.params.len());

        for p in decoded.params {
            match p {
                DecodedParam::Table { ranges, visibility } => {
                    let v1_vec: Vec<D3d12DescriptorRange> = ranges
                        .iter()
                        .map(|r| D3d12DescriptorRange {
                            range_type: r.range_type,
                            num_descriptors: r.num_descriptors,
                            base_shader_register: r.base_shader_register,
                            register_space: r.register_space,
                            offset_in_descriptors_from_table_start: r
                                .offset_in_descriptors_from_table_start,
                        })
                        .collect();
                    let v1_box = v1_vec.into_boxed_slice();
                    let v1_1_box = ranges.into_boxed_slice();
                    let v1_ptr = if v1_box.is_empty() {
                        ptr::null()
                    } else {
                        v1_box.as_ptr()
                    };
                    let v1_1_ptr = if v1_1_box.is_empty() {
                        ptr::null()
                    } else {
                        v1_1_box.as_ptr()
                    };
                    let n_ranges = v1_box.len() as u32;
                    ranges_v1_storage.push(v1_box);
                    ranges_v1_1_storage.push(v1_1_box);

                    params_v1.push(D3d12RootParameter {
                        parameter_type: 0,
                        inner: D3d12RootParameterUnion {
                            descriptor_table: D3d12RootDescriptorTable {
                                num_descriptor_ranges: n_ranges,
                                p_descriptor_ranges: v1_ptr,
                            },
                        },
                        shader_visibility: visibility,
                    });
                    params_v1_1.push(D3d12RootParameter1 {
                        parameter_type: 0,
                        inner: D3d12RootParameter1Union {
                            descriptor_table: D3d12RootDescriptorTable1 {
                                num_descriptor_ranges: n_ranges,
                                p_descriptor_ranges: v1_1_ptr,
                            },
                        },
                        shader_visibility: visibility,
                    });
                }
                DecodedParam::Constants {
                    shader_reg,
                    reg_space,
                    num_32bit_values,
                    visibility,
                } => {
                    let c = D3d12RootConstants {
                        shader_register: shader_reg,
                        register_space: reg_space,
                        num_32bit_values,
                    };
                    params_v1.push(D3d12RootParameter {
                        parameter_type: 1,
                        inner: D3d12RootParameterUnion { constants: c },
                        shader_visibility: visibility,
                    });
                    params_v1_1.push(D3d12RootParameter1 {
                        parameter_type: 1,
                        inner: D3d12RootParameter1Union { constants: c },
                        shader_visibility: visibility,
                    });
                }
                DecodedParam::Descriptor {
                    kind: p_kind,
                    shader_reg,
                    reg_space,
                    flags,
                    visibility,
                } => {
                    params_v1.push(D3d12RootParameter {
                        parameter_type: p_kind,
                        inner: D3d12RootParameterUnion {
                            descriptor: D3d12RootDescriptor {
                                shader_register: shader_reg,
                                register_space: reg_space,
                            },
                        },
                        shader_visibility: visibility,
                    });
                    params_v1_1.push(D3d12RootParameter1 {
                        parameter_type: p_kind,
                        inner: D3d12RootParameter1Union {
                            descriptor: D3d12RootDescriptor1 {
                                shader_register: shader_reg,
                                register_space: reg_space,
                                flags,
                            },
                        },
                        shader_visibility: visibility,
                    });
                }
            }
        }

        let params_v1_box = params_v1.into_boxed_slice();
        let params_v1_1_box = params_v1_1.into_boxed_slice();
        let samplers_box = decoded.static_samplers.into_boxed_slice();

        let p_params_v1 = if params_v1_box.is_empty() {
            ptr::null()
        } else {
            params_v1_box.as_ptr()
        };
        let p_params_v1_1 = if params_v1_1_box.is_empty() {
            ptr::null()
        } else {
            params_v1_1_box.as_ptr()
        };
        let p_samplers = if samplers_box.is_empty() {
            ptr::null()
        } else {
            samplers_box.as_ptr()
        };

        let d10 = D3d12RootSignatureDesc {
            num_parameters: params_v1_box.len() as u32,
            p_parameters: p_params_v1,
            num_static_samplers: samplers_box.len() as u32,
            p_static_samplers: p_samplers,
            flags: decoded.flags,
        };
        let d11 = D3d12RootSignatureDesc1 {
            num_parameters: params_v1_1_box.len() as u32,
            p_parameters: p_params_v1_1,
            num_static_samplers: samplers_box.len() as u32,
            p_static_samplers: p_samplers,
            flags: decoded.flags,
        };

        let lp_vtbl = match kind {
            DeserializerKind::Unversioned => VTBL_ROOT_SIG_DESERIALIZER.0.as_ptr(),
            DeserializerKind::Versioned => VTBL_VERSIONED_ROOT_SIG_DESERIALIZER.0.as_ptr(),
        };

        Box::into_raw(Box::new(Self {
            lp_vtbl,
            magic: DESERIALIZER_MAGIC,
            ref_count: AtomicU32::new(1),
            kind,
            native_version: decoded.native_version,
            _ranges_v1: ranges_v1_storage,
            _ranges_v1_1: ranges_v1_1_storage,
            _params_v1: params_v1_box,
            _params_v1_1: params_v1_1_box,
            _samplers: samplers_box,
            desc_v1: Box::new(d10),
            versioned_v1_0: Box::new(D3d12VersionedRootSignatureDesc {
                version: D3D_ROOT_SIGNATURE_VERSION_1_0,
                inner: D3d12VersionedRootSignatureUnion { desc_1_0: d10 },
            }),
            versioned_v1_1: Box::new(D3d12VersionedRootSignatureDesc {
                version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                inner: D3d12VersionedRootSignatureUnion { desc_1_1: d11 },
            }),
        }))
    }
}

unsafe fn valid_deserializer<'a>(
    ptr: *mut RootSigDeserializerComObject,
) -> Option<&'a RootSigDeserializerComObject> {
    if !is_valid_mut_ptr(ptr) || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: Caller passed a valid canonical aligned COM pointer; verified by magic tag.
    let obj = unsafe { &*ptr };
    if obj.magic == DESERIALIZER_MAGIC {
        Some(obj)
    } else {
        None
    }
}

unsafe fn deserializer_qi_impl(
    this: *mut RootSigDeserializerComObject,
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
    // SAFETY: `ppv` is non-null and canonical.
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    let Some(obj) = (unsafe { valid_deserializer(this) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_safe(riid) }) else {
        return E_INVALIDARG;
    };
    let matches_iface = iid == IID_IUNKNOWN
        || (obj.kind == DeserializerKind::Unversioned
            && iid == IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER)
        || (obj.kind == DeserializerKind::Versioned
            && iid == IID_ID3D12_VERSIONED_ROOT_SIGNATURE_DESERIALIZER);
    if matches_iface {
        let _ = saturating_add_ref(&obj.ref_count);
        // SAFETY: `ppv` is writable.
        unsafe { ptr::write_unaligned(ppv, this.cast::<c_void>()) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe fn deserializer_add_ref_impl(this: *mut RootSigDeserializerComObject) -> u32 {
    let Some(obj) = (unsafe { valid_deserializer(this) }) else {
        return 0;
    };
    saturating_add_ref(&obj.ref_count)
}

unsafe fn deserializer_release_impl(this: *mut RootSigDeserializerComObject) -> u32 {
    let Some(obj) = (unsafe { valid_deserializer(this) }) else {
        return 0;
    };
    match checked_sub_ref(&obj.ref_count) {
        Some(0) => {
            // SAFETY: Refcount reached zero; `this` was allocated via `Box::into_raw`.
            unsafe {
                (*this).magic = 0;
                drop(Box::from_raw(this));
            }
            0
        }
        Some(remaining) => remaining,
        None => 0,
    }
}

unsafe fn deserializer_get_desc_impl(
    this: *mut RootSigDeserializerComObject,
) -> *const D3d12RootSignatureDesc {
    let Some(obj) = (unsafe { valid_deserializer(this) }) else {
        return ptr::null();
    };
    ptr::from_ref(&*obj.desc_v1)
}

unsafe fn deserializer_get_desc_at_version_impl(
    this: *mut RootSigDeserializerComObject,
    convert_to_version: u32,
    pp_desc: *mut *const D3d12VersionedRootSignatureDesc,
) -> i32 {
    if !is_valid_mut_ptr(pp_desc) {
        return if pp_desc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    // SAFETY: `pp_desc` is non-null and canonical.
    unsafe { ptr::write_unaligned(pp_desc, ptr::null()) };
    let Some(obj) = (unsafe { valid_deserializer(this) }) else {
        return E_INVALIDARG;
    };
    match convert_to_version {
        D3D_ROOT_SIGNATURE_VERSION_1_0 => {
            // SAFETY: `pp_desc` is valid for writing.
            unsafe { ptr::write_unaligned(pp_desc, ptr::from_ref(&*obj.versioned_v1_0)) };
            S_OK
        }
        D3D_ROOT_SIGNATURE_VERSION_1_1 => {
            // SAFETY: `pp_desc` is valid for writing.
            unsafe { ptr::write_unaligned(pp_desc, ptr::from_ref(&*obj.versioned_v1_1)) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

unsafe fn deserializer_get_unconverted_desc_impl(
    this: *mut RootSigDeserializerComObject,
) -> *const D3d12VersionedRootSignatureDesc {
    let Some(obj) = (unsafe { valid_deserializer(this) }) else {
        return ptr::null();
    };
    if obj.native_version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
        ptr::from_ref(&*obj.versioned_v1_1)
    } else {
        ptr::from_ref(&*obj.versioned_v1_0)
    }
}

agility_com_fn!(deserializer_qi(this: *mut RootSigDeserializerComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => deserializer_qi_impl);
agility_com_fn!(deserializer_add_ref(this: *mut RootSigDeserializerComObject) -> u32 => deserializer_add_ref_impl);
agility_com_fn!(deserializer_release(this: *mut RootSigDeserializerComObject) -> u32 => deserializer_release_impl);
agility_com_fn!(deserializer_get_desc(this: *mut RootSigDeserializerComObject) -> *const D3d12RootSignatureDesc => deserializer_get_desc_impl);
agility_com_fn!(deserializer_get_desc_at_version(this: *mut RootSigDeserializerComObject, convert_to_version: u32, pp_desc: *mut *const D3d12VersionedRootSignatureDesc) -> i32 => deserializer_get_desc_at_version_impl);
agility_com_fn!(deserializer_get_unconverted_desc(this: *mut RootSigDeserializerComObject) -> *const D3d12VersionedRootSignatureDesc => deserializer_get_unconverted_desc_impl);

static VTBL_ROOT_SIG_DESERIALIZER: SyncVtbl<4> = SyncVtbl([
    deserializer_qi as *const c_void,
    deserializer_add_ref as *const c_void,
    deserializer_release as *const c_void,
    deserializer_get_desc as *const c_void,
]);

static VTBL_VERSIONED_ROOT_SIG_DESERIALIZER: SyncVtbl<5> = SyncVtbl([
    deserializer_qi as *const c_void,
    deserializer_add_ref as *const c_void,
    deserializer_release as *const c_void,
    deserializer_get_desc_at_version as *const c_void,
    deserializer_get_unconverted_desc as *const c_void,
]);

// ---- Public D3D12 Win64 ABI Exports ----

agility_abi_fn!(
    pub hle_d3d12_get_interface(
        rclsid: *const Guid,
        riid: *const Guid,
        ppv_debug: *mut *mut c_void,
    ) -> i32 {
        if !is_valid_mut_ptr(ppv_debug) {
            return if ppv_debug.is_null() {
                E_POINTER
            } else {
                E_INVALIDARG
            };
        }
        // SAFETY: `ppv_debug` was checked non-null and canonical.
        unsafe { ptr::write_unaligned(ppv_debug, ptr::null_mut()) };
        let (Some(clsid), Some(iid)) = (
            unsafe { read_guid_safe(rclsid) },
            unsafe { read_guid_safe(riid) },
        ) else {
            return E_INVALIDARG;
        };

        if clsid == CLSID_D3D12_SDK_CONFIGURATION {
            if iid == IID_IUNKNOWN
                || iid == IID_ID3D12_SDK_CONFIGURATION
                || iid == IID_ID3D12_SDK_CONFIGURATION1
            {
                let obj = Box::into_raw(Box::new(SdkConfigComObject {
                    lp_vtbl: VTBL_SDK_CONFIG1.0.as_ptr(),
                    magic: SDK_CONFIG_MAGIC,
                    ref_count: AtomicU32::new(1),
                }));
                // SAFETY: `ppv_debug` is non-null and canonical.
                unsafe { ptr::write_unaligned(ppv_debug, obj.cast::<c_void>()) };
                return S_OK;
            }
            return E_NOINTERFACE;
        }

        if clsid == CLSID_D3D12_DEBUG {
            return E_NOINTERFACE;
        }

        CLASS_E_CLASSNOTAVAILABLE
    }
);

agility_abi_fn!(
    pub hle_d3d12_get_debug_interface(_riid: *const Guid, ppv_debug: *mut *mut c_void) -> i32 {
        if !is_valid_mut_ptr(ppv_debug) {
            return if ppv_debug.is_null() {
                E_POINTER
            } else {
                E_INVALIDARG
            };
        }
        // SAFETY: `ppv_debug` is non-null and canonical.
        unsafe { ptr::write_unaligned(ppv_debug, ptr::null_mut()) };
        E_NOINTERFACE
    }
);

agility_abi_fn!(
    pub hle_d3d12_enable_experimental_features(
        num_features: u32,
        p_iids: *const Guid,
        p_config_structs: *const c_void,
        p_config_struct_sizes: *const u32,
    ) -> i32 {
        if num_features > MAX_EXPERIMENTAL_FEATURES {
            return E_INVALIDARG;
        }
        if num_features > 0 && !is_valid_ptr(p_iids) {
            return E_INVALIDARG;
        }
        if !p_config_structs.is_null() && !is_valid_ptr(p_config_structs) {
            return E_INVALIDARG;
        }
        if !p_config_struct_sizes.is_null() && !is_valid_ptr(p_config_struct_sizes) {
            return E_INVALIDARG;
        }
        if !p_config_structs.is_null() && p_config_struct_sizes.is_null() {
            return E_INVALIDARG;
        }
        S_OK
    }
);

fn create_deserializer_common(
    p_src_data: *const u8,
    src_data_size: usize,
    riid_ptr: *const Guid,
    pp_deserializer: *mut *mut c_void,
    kind: DeserializerKind,
) -> i32 {
    if !is_valid_mut_ptr(pp_deserializer) {
        return if pp_deserializer.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    // SAFETY: `pp_deserializer` is non-null and canonical.
    unsafe { ptr::write_unaligned(pp_deserializer, ptr::null_mut()) };
    if !is_valid_ptr(p_src_data) || src_data_size == 0 {
        return E_INVALIDARG;
    }
    let Some(iid) = (unsafe { read_guid_safe(riid_ptr) }) else {
        return E_INVALIDARG;
    };
    let expected_iid = match kind {
        DeserializerKind::Unversioned => IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER,
        DeserializerKind::Versioned => IID_ID3D12_VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
    };
    if iid != IID_IUNKNOWN && iid != expected_iid {
        return E_NOINTERFACE;
    }
    if src_data_size > 16 * 1024 * 1024 {
        return E_INVALIDARG;
    }
    if (p_src_data as usize)
        .checked_add(src_data_size)
        .map_or(true, |end| end > MAX_GUEST_USER_ADDR)
    {
        return E_INVALIDARG;
    }
    // SAFETY: `p_src_data` is non-null, canonical, and bounded to `src_data_size`.
    let bytes = unsafe { std::slice::from_raw_parts(p_src_data, src_data_size) };
    let Some(decoded) = decode_root_signature_bytes(bytes) else {
        return E_INVALIDARG;
    };
    let obj = RootSigDeserializerComObject::from_decoded(decoded, kind);
    // SAFETY: `pp_deserializer` is non-null and canonical.
    unsafe { ptr::write_unaligned(pp_deserializer, obj.cast::<c_void>()) };
    S_OK
}

agility_abi_fn!(
    pub hle_d3d12_create_root_signature_deserializer(
        p_src_data: *const c_void,
        src_data_size: usize,
        p_root_signature_deserializer_interface: *const Guid,
        pp_root_signature_deserializer: *mut *mut c_void,
    ) -> i32 {
        create_deserializer_common(
            p_src_data.cast::<u8>(),
            src_data_size,
            p_root_signature_deserializer_interface,
            pp_root_signature_deserializer,
            DeserializerKind::Unversioned,
        )
    }
);

agility_abi_fn!(
    pub hle_d3d12_create_versioned_root_signature_deserializer(
        p_src_data: *const c_void,
        src_data_size: usize,
        p_root_signature_deserializer_interface: *const Guid,
        pp_root_signature_deserializer: *mut *mut c_void,
    ) -> i32 {
        create_deserializer_common(
            p_src_data.cast::<u8>(),
            src_data_size,
            p_root_signature_deserializer_interface,
            pp_root_signature_deserializer,
            DeserializerKind::Versioned,
        )
    }
);

/// Resolves Agility SDK / deserializer D3D12 export addresses for `linux64_exec` and `GetProcAddress`.
#[must_use]
pub fn lookup_d3d12_agility_export(sym_name: &str) -> Option<u64> {
    let addr: usize = match sym_name {
        "D3D12GetInterface" => hle_d3d12_get_interface as *const () as usize,
        "D3D12GetDebugInterface" => hle_d3d12_get_debug_interface as *const () as usize,
        "D3D12EnableExperimentalFeatures" => {
            hle_d3d12_enable_experimental_features as *const () as usize
        }
        "D3D12CreateRootSignatureDeserializer" => {
            hle_d3d12_create_root_signature_deserializer as *const () as usize
        }
        "D3D12CreateVersionedRootSignatureDeserializer" => {
            hle_d3d12_create_versioned_root_signature_deserializer as *const () as usize
        }
        "D3D12SDKVersion" => (&raw const D3D12_AGILITY_SDK_VERSION) as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
        (fn($($arg:ty),* $(,)?)) => { unsafe extern "win64" fn($($arg),*) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
        (fn($($arg:ty),* $(,)?)) => { unsafe extern "system" fn($($arg),*) };
    }

    fn build_test_dxbc_rts0(version: u32, flags: u32) -> Vec<u8> {
        let mut rts = Vec::new();
        // Header (24 bytes): version, num_params=3, params_off=24, num_samplers=1, samplers_off=..., flags
        rts.extend_from_slice(&version.to_le_bytes());
        rts.extend_from_slice(&3u32.to_le_bytes());
        rts.extend_from_slice(&24u32.to_le_bytes());
        rts.extend_from_slice(&1u32.to_le_bytes());
        let samplers_off_pos = rts.len();
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&flags.to_le_bytes());

        // 3 parameter headers (3 * 12 = 36 bytes, starting at offset 24)
        // Param 0: DescriptorTable (kind=0, vis=5)
        let param0_payload_off = 24u32 + 36u32;
        let ranges_off = param0_payload_off + 8;
        let range_bytes = if version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
            24u32
        } else {
            20u32
        };
        let param1_payload_off = ranges_off + range_bytes;
        let param2_payload_off = param1_payload_off + 12;
        let samplers_off = param2_payload_off
            + if version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
                12
            } else {
                8
            };

        rts[samplers_off_pos..samplers_off_pos + 4].copy_from_slice(&samplers_off.to_le_bytes());

        // Param 0 header
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&5u32.to_le_bytes()); // PIXEL
        rts.extend_from_slice(&param0_payload_off.to_le_bytes());
        // Param 1 header: Constants (kind=1, vis=0 ALL)
        rts.extend_from_slice(&1u32.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&param1_payload_off.to_le_bytes());
        // Param 2 header: RootCBV (kind=2, vis=1 VERTEX)
        rts.extend_from_slice(&2u32.to_le_bytes());
        rts.extend_from_slice(&1u32.to_le_bytes());
        rts.extend_from_slice(&param2_payload_off.to_le_bytes());

        // Param 0 payload: 1 descriptor range
        rts.extend_from_slice(&1u32.to_le_bytes());
        rts.extend_from_slice(&ranges_off.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes()); // SRV
        rts.extend_from_slice(&4u32.to_le_bytes()); // NumDescriptors
        rts.extend_from_slice(&2u32.to_le_bytes()); // t2
        rts.extend_from_slice(&1u32.to_le_bytes()); // space1
        if version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
            rts.extend_from_slice(&0x2u32.to_le_bytes()); // DATA_STATIC_WHILE_SET_AT_EXECUTE
        }
        rts.extend_from_slice(&0u32.to_le_bytes()); // OffsetInTable

        // Param 1 payload: RootConstants (b0, space0, 8 DWORDs)
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&8u32.to_le_bytes());

        // Param 2 payload: RootCBV (b3, space2)
        rts.extend_from_slice(&3u32.to_le_bytes());
        rts.extend_from_slice(&2u32.to_le_bytes());
        if version >= D3D_ROOT_SIGNATURE_VERSION_1_1 {
            rts.extend_from_slice(&0x4u32.to_le_bytes()); // DATA_STATIC
        }

        // Static sampler (52 bytes)
        rts.extend_from_slice(&21u32.to_le_bytes()); // MIN_MAG_MIP_LINEAR
        rts.extend_from_slice(&1u32.to_le_bytes()); // WRAP
        rts.extend_from_slice(&1u32.to_le_bytes());
        rts.extend_from_slice(&1u32.to_le_bytes());
        rts.extend_from_slice(&0.0f32.to_le_bytes());
        rts.extend_from_slice(&1u32.to_le_bytes());
        rts.extend_from_slice(&1u32.to_le_bytes()); // NEVER
        rts.extend_from_slice(&0u32.to_le_bytes());
        rts.extend_from_slice(&0.0f32.to_le_bytes());
        rts.extend_from_slice(&1000.0f32.to_le_bytes());
        rts.extend_from_slice(&4u32.to_le_bytes()); // s4
        rts.extend_from_slice(&0u32.to_le_bytes()); // space0
        rts.extend_from_slice(&5u32.to_le_bytes()); // PIXEL

        // Wrap in DXBC container
        let mut dxbc = Vec::new();
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]); // digest
        dxbc.extend_from_slice(&1u32.to_le_bytes()); // major/minor
        let total_size = 36u32 + 8u32 + rts.len() as u32;
        dxbc.extend_from_slice(&total_size.to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes()); // num_chunks = 1
        dxbc.extend_from_slice(&36u32.to_le_bytes()); // chunk 0 offset
        dxbc.extend_from_slice(b"RTS0");
        dxbc.extend_from_slice(&(rts.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&rts);
        dxbc
    }

    #[test]
    fn d3d12_get_interface_handles_sdk_config_debug_and_unknown_clsids() {
        let mut out: *mut c_void = 0xDEADusize as *mut c_void;

        // 1. Null ppv returns E_POINTER.
        assert_eq!(
            unsafe {
                hle_d3d12_get_interface(
                    &CLSID_D3D12_SDK_CONFIGURATION,
                    &IID_ID3D12_SDK_CONFIGURATION,
                    ptr::null_mut(),
                )
            },
            E_POINTER
        );

        // 2. CLSID_D3D12Debug sets *ppv = NULL and returns E_NOINTERFACE.
        assert_eq!(
            unsafe { hle_d3d12_get_interface(&CLSID_D3D12_DEBUG, &IID_IUNKNOWN, &mut out) },
            E_NOINTERFACE
        );
        assert!(out.is_null());

        // 3. Unknown CLSID sets *ppv = NULL and returns CLASS_E_CLASSNOTAVAILABLE.
        out = 0xDEADusize as *mut c_void;
        let unknown_clsid = Guid::new(0x1234_5678, 0x9ABC, 0xDEF0, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            unsafe { hle_d3d12_get_interface(&unknown_clsid, &IID_IUNKNOWN, &mut out) },
            CLASS_E_CLASSNOTAVAILABLE
        );
        assert!(out.is_null());

        // 4. CLSID_D3D12SDKConfiguration with unknown IID returns E_NOINTERFACE and NULL.
        out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                hle_d3d12_get_interface(&CLSID_D3D12_SDK_CONFIGURATION, &unknown_clsid, &mut out)
            },
            E_NOINTERFACE
        );
        assert!(out.is_null());

        // 5. CLSID_D3D12SDKConfiguration + IID_ID3D12SDKConfiguration returns valid COM interface.
        assert_eq!(
            unsafe {
                hle_d3d12_get_interface(
                    &CLSID_D3D12_SDK_CONFIGURATION,
                    &IID_ID3D12_SDK_CONFIGURATION,
                    &mut out,
                )
            },
            S_OK
        );
        assert!(!out.is_null());

        unsafe {
            let vtbl = *(out as *const *const *const c_void);
            let qi: abi_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
                std::mem::transmute(*vtbl.add(0));
            let add_ref: abi_fn!(fn(*mut c_void) -> u32) = std::mem::transmute(*vtbl.add(1));
            let release: abi_fn!(fn(*mut c_void) -> u32) = std::mem::transmute(*vtbl.add(2));
            let set_ver: abi_fn!(fn(*mut c_void, u32, *const u8) -> i32) =
                std::mem::transmute(*vtbl.add(3));
            let create_factory: abi_fn!(
                fn(*mut c_void, u32, *const u8, *const Guid, *mut *mut c_void) -> i32
            ) = std::mem::transmute(*vtbl.add(4));
            let free_unused: abi_fn!(fn(*mut c_void)) = std::mem::transmute(*vtbl.add(5));

            assert_eq!(set_ver(out, 610, c"D3D12\\".as_ptr().cast()), S_OK);
            assert_eq!(configured_sdk_version(), Some((610, "D3D12\\".to_owned())));

            let mut cfg1: *mut c_void = ptr::null_mut();
            assert_eq!(qi(out, &IID_ID3D12_SDK_CONFIGURATION1, &mut cfg1), S_OK);
            assert_eq!(cfg1, out);

            let mut factory: *mut c_void = 0xBEEFusize as *mut c_void;
            assert_eq!(
                create_factory(
                    cfg1,
                    610,
                    c"D3D12\\".as_ptr().cast(),
                    &IID_IUNKNOWN,
                    &mut factory
                ),
                E_NOINTERFACE
            );
            assert!(factory.is_null());
            free_unused(cfg1);

            assert_eq!(add_ref(out), 3);
            assert_eq!(release(out), 2);
            assert_eq!(release(cfg1), 1);
            assert_eq!(release(out), 0);
        }

        // 6. Debug & experimental feature probes behave cleanly.
        let mut dbg: *mut c_void = 0xCAFEusize as *mut c_void;
        assert_eq!(
            unsafe { hle_d3d12_get_debug_interface(&IID_IUNKNOWN, &mut dbg) },
            E_NOINTERFACE
        );
        assert!(dbg.is_null());
        assert_eq!(
            unsafe {
                hle_d3d12_enable_experimental_features(0, ptr::null(), ptr::null(), ptr::null())
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                hle_d3d12_enable_experimental_features(1, ptr::null(), ptr::null(), ptr::null())
            },
            E_INVALIDARG
        );
    }

    #[test]
    fn root_signature_deserializer_decodes_dxbc_rts0_and_alrs_blobs() {
        // 1. Unversioned deserializer on DXBC RTS0 v1.0
        let dxbc_v1 = build_test_dxbc_rts0(D3D_ROOT_SIGNATURE_VERSION_1_0, 0x11);
        let mut deser: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d3d12_create_root_signature_deserializer(
                    dxbc_v1.as_ptr().cast(),
                    dxbc_v1.len(),
                    &IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER,
                    &mut deser,
                )
            },
            S_OK
        );
        assert!(!deser.is_null());

        unsafe {
            let vtbl = *(deser as *const *const *const c_void);
            let release: abi_fn!(fn(*mut c_void) -> u32) = std::mem::transmute(*vtbl.add(2));
            let get_desc: abi_fn!(fn(*mut c_void) -> *const D3d12RootSignatureDesc) =
                std::mem::transmute(*vtbl.add(3));
            let desc = &*get_desc(deser);
            assert_eq!(desc.num_parameters, 3);
            assert_eq!(desc.num_static_samplers, 1);
            assert_eq!(desc.flags, 0x11);
            let params = std::slice::from_raw_parts(desc.p_parameters, 3);
            assert_eq!(params[0].parameter_type, 0);
            assert_eq!(params[0].shader_visibility, 5);
            assert_eq!(params[0].inner.descriptor_table.num_descriptor_ranges, 1);
            let r0 = &*params[0].inner.descriptor_table.p_descriptor_ranges;
            assert_eq!(r0.base_shader_register, 2);
            assert_eq!(r0.register_space, 1);
            assert_eq!(r0.num_descriptors, 4);
            assert_eq!(params[1].parameter_type, 1);
            assert_eq!(params[1].inner.constants.num_32bit_values, 8);
            assert_eq!(params[2].parameter_type, 2);
            assert_eq!(params[2].inner.descriptor.shader_register, 3);
            assert_eq!(params[2].inner.descriptor.register_space, 2);
            let samplers = std::slice::from_raw_parts(desc.p_static_samplers, 1);
            assert_eq!(samplers[0].shader_register, 4);
            assert_eq!(samplers[0].shader_visibility, 5);
            assert_eq!(release(deser), 0);
        }

        // 2. Versioned deserializer on DXBC RTS0 v1.1
        let dxbc_v11 = build_test_dxbc_rts0(D3D_ROOT_SIGNATURE_VERSION_1_1, 0x25);
        let mut vdeser: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d3d12_create_versioned_root_signature_deserializer(
                    dxbc_v11.as_ptr().cast(),
                    dxbc_v11.len(),
                    &IID_ID3D12_VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                    &mut vdeser,
                )
            },
            S_OK
        );
        assert!(!vdeser.is_null());

        unsafe {
            let vtbl = *(vdeser as *const *const *const c_void);
            let release: abi_fn!(fn(*mut c_void) -> u32) = std::mem::transmute(*vtbl.add(2));
            let get_at_ver: abi_fn!(
                fn(*mut c_void, u32, *mut *const D3d12VersionedRootSignatureDesc) -> i32
            ) = std::mem::transmute(*vtbl.add(3));
            let get_unconv: abi_fn!(fn(*mut c_void) -> *const D3d12VersionedRootSignatureDesc) =
                std::mem::transmute(*vtbl.add(4));

            let unconv = &*get_unconv(vdeser);
            assert_eq!(unconv.version, D3D_ROOT_SIGNATURE_VERSION_1_1);
            assert_eq!(unconv.inner.desc_1_1.flags, 0x25);
            let p11 = std::slice::from_raw_parts(unconv.inner.desc_1_1.p_parameters, 3);
            let r11 = &*p11[0].inner.descriptor_table.p_descriptor_ranges;
            assert_eq!(r11.flags, 0x2);
            assert_eq!(p11[2].inner.descriptor.flags, 0x4);

            let mut conv_v10: *const D3d12VersionedRootSignatureDesc = ptr::null();
            assert_eq!(
                get_at_ver(vdeser, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut conv_v10),
                S_OK
            );
            assert_eq!((*conv_v10).version, D3D_ROOT_SIGNATURE_VERSION_1_0);
            assert_eq!(get_at_ver(vdeser, 99, &mut conv_v10), E_INVALIDARG);
            assert!(conv_v10.is_null());
            assert_eq!(release(vdeser), 0);
        }

        // 3. ALRS v1 and invalid payload error paths.
        let alrs_v1 = [b'A', b'L', b'R', b'S', 1, 0, 0, 0];
        let mut alrs_deser: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_d3d12_create_root_signature_deserializer(
                    alrs_v1.as_ptr().cast(),
                    alrs_v1.len(),
                    &IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER,
                    &mut alrs_deser,
                )
            },
            S_OK
        );
        unsafe {
            let vtbl = *(alrs_deser as *const *const *const c_void);
            let release: abi_fn!(fn(*mut c_void) -> u32) = std::mem::transmute(*vtbl.add(2));
            let get_desc: abi_fn!(fn(*mut c_void) -> *const D3d12RootSignatureDesc) =
                std::mem::transmute(*vtbl.add(3));
            assert_eq!((*get_desc(alrs_deser)).num_parameters, 0);
            assert_eq!(release(alrs_deser), 0);
        }

        let bad = [0xDEu8, 0xAD, 0xBE, 0xEF, 0, 0, 0, 0];
        assert_eq!(
            unsafe {
                hle_d3d12_create_root_signature_deserializer(
                    bad.as_ptr().cast(),
                    bad.len(),
                    &IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER,
                    &mut alrs_deser,
                )
            },
            E_INVALIDARG
        );
        assert!(alrs_deser.is_null());

        for sym in [
            "D3D12GetInterface",
            "D3D12GetDebugInterface",
            "D3D12EnableExperimentalFeatures",
            "D3D12CreateRootSignatureDeserializer",
            "D3D12CreateVersionedRootSignatureDeserializer",
            "D3D12SDKVersion",
        ] {
            assert!(lookup_d3d12_agility_export(sym).is_some(), "missing {sym}");
        }

        for dll in ["d3d12.dll", "D3D12Core.dll"] {
            for sym in [
                "D3D12GetInterface",
                "D3D12CreateRootSignatureDeserializer",
                "D3D12CreateVersionedRootSignatureDeserializer",
                "D3D12SerializeVersionedRootSignature",
                "D3D12EnableExperimentalFeatures",
            ] {
                assert_eq!(
                    crate::resolver::classify_import(
                        dll,
                        &al_loader::ImportSymbol::ByName {
                            hint: 0,
                            name: sym.to_owned(),
                        },
                    ),
                    crate::resolver::ImportResolution::HleImplemented,
                    "resolver classification mismatch for {dll}!{sym}"
                );
            }
        }
    }
}
