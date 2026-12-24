//! Pure-Rust Win64 ABI `d3dcompiler_47.dll` COM `ID3DBlob`, DXBC container parser/builder
//! (with Microsoft DXBC MD5 checksum), `D3DGetBlobPart`, signature extraction helpers,
//! `D3DStripShader`, and minimal `D3DReflect` (`ID3D12ShaderReflection` / `ID3D11ShaderReflection`).
//!
//! Written strictly from public Microsoft Direct3D compiler and shader reflection header
//! specifications (`d3dcompiler.h`, `d3d12shader.h`, `d3d11shader.h`, `d3dcommon.h`) using Rust `std`.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3dcompiler/

use crate::d3d12_com::{
    Guid, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, IID_ID3DBLOB,
    IID_IUNKNOWN, S_OK,
};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::{c_void, CString};
use std::mem::size_of;
use std::ptr::{self, NonNull};
use std::sync::atomic::{fence, AtomicU32, Ordering};
use std::sync::Arc;

/// Maximum buffer size allowed for a single `ID3DBlob` or DXBC container (64 MiB).
pub const D3DCOMPILER_MAX_BLOB_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of chunks allowed inside a parsed or built DXBC container.
pub const D3DCOMPILER_MAX_DXBC_CHUNKS: usize = 256;

const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;
const BLOB_COM_MAGIC: u64 = 0x414C_4433_4442_4C01;
const REFLECT_COM_MAGIC: u64 = 0x414C_4433_4452_4602;
const REFLECT_CB_COM_MAGIC: u64 = 0x414C_4433_4443_4203;
const REFLECT_VAR_COM_MAGIC: u64 = 0x414C_4433_4456_5204;
const REFLECT_TYPE_COM_MAGIC: u64 = 0x414C_4433_4454_5905;

const DXBC_MAGIC: [u8; 4] = *b"DXBC";
const DXBC_HEADER_BYTES: usize = 32;
const MAX_RDEF_ENTRIES: usize = 4096;
const MAX_SIG_ELEMENTS: usize = 1024;
const MAX_SM5_INSTRUCTIONS: usize = 65_536;

// ---- Shader Reflection COM Interface IIDs (`d3d12shader.h` / `d3d11shader.h`) ----

/// `IID_ID3D12ShaderReflection` (`{5a58797d-a72c-478d-8ba2-efc6b0efe88e}`).
pub const IID_ID3D12_SHADER_REFLECTION: Guid = Guid::new(
    0x5a58_797d,
    0xa72c,
    0x478d,
    [0x8b, 0xa2, 0xef, 0xc6, 0xb0, 0xef, 0xe8, 0x8e],
);

/// `IID_ID3D11ShaderReflection` (`{8d536ca1-0cca-4956-a837-786963755584}`).
pub const IID_ID3D11_SHADER_REFLECTION: Guid = Guid::new(
    0x8d53_6ca1,
    0x0cca,
    0x4956,
    [0xa8, 0x37, 0x78, 0x69, 0x63, 0x75, 0x55, 0x84],
);

/// `IID_ID3D12ShaderReflectionConstantBuffer` (`{c59598b4-48b3-4869-b9b1-b1618b14a8b7}`).
pub const IID_ID3D12_SHADER_REFLECTION_CONSTANT_BUFFER: Guid = Guid::new(
    0xc595_98b4,
    0x48b3,
    0x4869,
    [0xb9, 0xb1, 0xb1, 0x61, 0x8b, 0x14, 0xa8, 0xb7],
);

/// `IID_ID3D11ShaderReflectionConstantBuffer` (`{eb62d63d-93dd-4318-8ae8-c6f83ad371b8}`).
pub const IID_ID3D11_SHADER_REFLECTION_CONSTANT_BUFFER: Guid = Guid::new(
    0xeb62_d63d,
    0x93dd,
    0x4318,
    [0x8a, 0xe8, 0xc6, 0xf8, 0x3a, 0xd3, 0x71, 0xb8],
);

// ---- `D3D_BLOB_PART` Constants (`d3dcompiler.h`) ----

pub const D3D_BLOB_INPUT_SIGNATURE_BLOB: u32 = 0;
pub const D3D_BLOB_OUTPUT_SIGNATURE_BLOB: u32 = 1;
pub const D3D_BLOB_INPUT_AND_OUTPUT_SIGNATURE_BLOB: u32 = 2;
pub const D3D_BLOB_PATCH_CONSTANT_SIGNATURE_BLOB: u32 = 3;
pub const D3D_BLOB_ALL_SIGNATURE_BLOB: u32 = 4;
pub const D3D_BLOB_DEBUG_INFO: u32 = 5;
pub const D3D_BLOB_LEGACY_SHADER: u32 = 6;
pub const D3D_BLOB_XNA_PREPASS_SHADER: u32 = 7;
pub const D3D_BLOB_XNA_SHADER: u32 = 8;
pub const D3D_BLOB_PDB: u32 = 9;
pub const D3D_BLOB_PRIVATE_DATA: u32 = 10;
pub const D3D_BLOB_ROOT_SIGNATURE: u32 = 11;
pub const D3D_BLOB_DEBUG_NAME: u32 = 12;
pub const D3D_BLOB_TEST_ALTERNATE_SHADER: u32 = 0x8000;
pub const D3D_BLOB_TEST_COMPILE_DETAILS: u32 = 0x8001;
pub const D3D_BLOB_TEST_COMPILE_PERF: u32 = 0x8002;
pub const D3D_BLOB_TEST_COMPILE_REPORT: u32 = 0x8003;

// ---- `D3DCOMPILER_STRIP_FLAGS` Constants (`d3dcompiler.h`) ----

pub const D3DCOMPILER_STRIP_REFLECTION_DATA: u32 = 0x0000_0001;
pub const D3DCOMPILER_STRIP_DEBUG_INFO: u32 = 0x0000_0002;
pub const D3DCOMPILER_STRIP_TEST_BLOBS: u32 = 0x0000_0004;
pub const D3DCOMPILER_STRIP_PRIVATE_DATA: u32 = 0x0000_0008;
pub const D3DCOMPILER_STRIP_ROOT_SIGNATURE: u32 = 0x0000_0010;
const D3DCOMPILER_STRIP_KNOWN_MASK: u32 = D3DCOMPILER_STRIP_REFLECTION_DATA
    | D3DCOMPILER_STRIP_DEBUG_INFO
    | D3DCOMPILER_STRIP_TEST_BLOBS
    | D3DCOMPILER_STRIP_PRIVATE_DATA
    | D3DCOMPILER_STRIP_ROOT_SIGNATURE;

// ---- `D3D_FEATURE_LEVEL` Constants (`d3dcommon.h`) ----

pub const D3D_FEATURE_LEVEL_10_0: u32 = 0xA000;
pub const D3D_FEATURE_LEVEL_10_1: u32 = 0xA100;
pub const D3D_FEATURE_LEVEL_11_0: u32 = 0xB000;
pub const D3D_FEATURE_LEVEL_11_1: u32 = 0xB100;
pub const D3D_FEATURE_LEVEL_12_0: u32 = 0xC000;

// ---- ABI & Pointer Helpers ----

macro_rules! d3dc_pub_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

macro_rules! d3dc_com_fn {
    ($name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty => $body:ident) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret {
            unsafe { $body($($arg),*) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "system" fn $name($($arg: $ty),*) -> $ret {
            unsafe { $body($($arg),*) }
        }
    };
}

#[repr(transparent)]
struct SyncVtbl<const N: usize>([*const c_void; N]);
// SAFETY: Static vtable arrays contain only immutable function pointers.
unsafe impl<const N: usize> Sync for SyncVtbl<N> {}

#[inline]
fn is_valid_guest_range(addr: usize, len: usize) -> bool {
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
        && addr
            .checked_add(len)
            .is_some_and(|end| end <= MAX_VALID_GUEST_PTR)
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    is_valid_guest_range(ptr as usize, size_of::<T>())
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    is_valid_guest_range(ptr as usize, size_of::<T>())
}

#[inline]
fn is_valid_guest_void_ptr(ptr: *const c_void, len: usize) -> bool {
    is_valid_guest_range(ptr as usize, len)
}

#[inline]
fn is_valid_guest_void_mut_ptr(ptr: *mut c_void, len: usize) -> bool {
    is_valid_guest_range(ptr as usize, len)
}

unsafe fn init_out_ptr<T>(ppv: *mut *mut T) -> Result<(), i32> {
    if !is_valid_guest_mut_ptr(ppv) {
        return Err(E_POINTER);
    }
    // SAFETY: Caller verified `ppv` is non-null and within canonical user-mode range.
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    Ok(())
}

unsafe fn read_guid_safe(ptr: *const Guid) -> Option<Guid> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    // SAFETY: Caller verified `ptr` points to a readable 16-byte `Guid`.
    Some(unsafe { ptr::read_unaligned(ptr) })
}

unsafe fn read_cstr_guest(ptr: *const u8, max_len: usize) -> Option<String> {
    if !is_valid_guest_ptr(ptr) {
        return None;
    }
    let bounded_len = max_len.min(MAX_VALID_GUEST_PTR.saturating_sub(ptr as usize));
    let mut bytes = Vec::new();
    for i in 0..bounded_len {
        // SAFETY: Caller supplies a NUL-terminated C string pointer within canonical range.
        let b = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    None
}

// ---- `ID3DBlob` COM Object & `D3DCreateBlob` ----

/// Standalone Win64 COM `ID3DBlob` (`ID3D10Blob`) object backed by a bounded,
/// zero-initialized, 16-byte aligned heap buffer.
#[repr(C)]
pub struct D3dBlobComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    ptr: NonNull<u8>,
    layout: Layout,
    len: usize,
}

// SAFETY: The backing allocation is uniquely owned by this refcounted object until dropped.
unsafe impl Send for D3dBlobComObject {}
// SAFETY: `D3dBlobComObject` exposes immutable pointer/size metadata via atomic refcount.
unsafe impl Sync for D3dBlobComObject {}

impl Drop for D3dBlobComObject {
    fn drop(&mut self) {
        self.magic = 0;
        // SAFETY: `self.ptr` was allocated with `self.layout` in `D3dBlobComObject::allocate`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

impl D3dBlobComObject {
    fn allocate(size: usize) -> Result<*mut Self, i32> {
        if size > D3DCOMPILER_MAX_BLOB_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        let alloc_bytes = size.max(1);
        let layout = Layout::from_size_align(alloc_bytes, 16).map_err(|_| E_OUTOFMEMORY)?;
        // SAFETY: `alloc_bytes >= 1` and alignment 16 is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(E_OUTOFMEMORY);
        };
        Ok(Box::into_raw(Box::new(Self {
            lp_vtbl: VTBL_ID3D_BLOB.0.as_ptr(),
            magic: BLOB_COM_MAGIC,
            ref_count: AtomicU32::new(1),
            ptr,
            layout,
            len: size,
        })))
    }

    fn from_bytes(bytes: &[u8]) -> Result<*mut Self, i32> {
        let raw_obj = Self::allocate(bytes.len())?;
        if !bytes.is_empty() {
            // SAFETY: `raw_obj` was just allocated with capacity >= `bytes.len()`.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), (*raw_obj).ptr.as_ptr(), bytes.len());
            }
        }
        Ok(raw_obj)
    }

    /// Current `IUnknown` reference count.
    #[must_use]
    pub fn current_ref_count(&self) -> u32 {
        self.ref_count.load(Ordering::Acquire)
    }

    /// Borrows the underlying byte slice safely.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` owns `self.len` initialized bytes while `self` is alive.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }
}

unsafe fn valid_blob<'a>(ptr: *mut D3dBlobComObject) -> Option<&'a D3dBlobComObject> {
    if !is_valid_guest_mut_ptr(ptr)
        || (ptr as usize) % std::mem::align_of::<D3dBlobComObject>() != 0
    {
        return None;
    }
    // SAFETY: Non-null aligned address above minimum guard page; validated by magic tag.
    let obj = unsafe { &*ptr };
    (obj.magic == BLOB_COM_MAGIC).then_some(obj)
}

fn saturating_add_ref(counter: &AtomicU32) -> u32 {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if cur == u32::MAX {
            return u32::MAX;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return cur + 1,
            Err(next) => cur = next,
        }
    }
}

unsafe fn blob_qi_impl(
    this: *mut D3dBlobComObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_blob(this) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_safe(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN || iid == IID_ID3DBLOB {
        saturating_add_ref(&obj.ref_count);
        // SAFETY: `ppv` was verified writable by `init_out_ptr`.
        unsafe { ptr::write_unaligned(ppv, this.cast::<c_void>()) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe fn blob_add_ref_impl(this: *mut D3dBlobComObject) -> u32 {
    let Some(obj) = (unsafe { valid_blob(this) }) else {
        return 0;
    };
    saturating_add_ref(&obj.ref_count)
}

unsafe fn blob_release_impl(this: *mut D3dBlobComObject) -> u32 {
    let Some(obj) = (unsafe { valid_blob(this) }) else {
        return 0;
    };
    let mut cur = obj.ref_count.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        match obj
            .ref_count
            .compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                if cur == 1 {
                    fence(Ordering::Acquire);
                    // SAFETY: Refcount reached zero; `this` was allocated via `Box::into_raw`.
                    unsafe { drop(Box::from_raw(this)) };
                    return 0;
                }
                return cur - 1;
            }
            Err(next) => cur = next,
        }
    }
}

unsafe fn blob_get_buffer_pointer_impl(this: *mut D3dBlobComObject) -> *mut c_void {
    let Some(obj) = (unsafe { valid_blob(this) }) else {
        return ptr::null_mut();
    };
    obj.ptr.as_ptr().cast::<c_void>()
}

unsafe fn blob_get_buffer_size_impl(this: *mut D3dBlobComObject) -> usize {
    let Some(obj) = (unsafe { valid_blob(this) }) else {
        return 0;
    };
    obj.len
}

d3dc_com_fn!(blob_qi(this: *mut D3dBlobComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => blob_qi_impl);
d3dc_com_fn!(blob_add_ref(this: *mut D3dBlobComObject) -> u32 => blob_add_ref_impl);
d3dc_com_fn!(blob_release(this: *mut D3dBlobComObject) -> u32 => blob_release_impl);
d3dc_com_fn!(blob_get_ptr(this: *mut D3dBlobComObject) -> *mut c_void => blob_get_buffer_pointer_impl);
d3dc_com_fn!(blob_get_size(this: *mut D3dBlobComObject) -> usize => blob_get_buffer_size_impl);

static VTBL_ID3D_BLOB: SyncVtbl<5> = SyncVtbl([
    blob_qi as *const c_void,
    blob_add_ref as *const c_void,
    blob_release as *const c_void,
    blob_get_ptr as *const c_void,
    blob_get_size as *const c_void,
]);

// ---- MD5 & Microsoft DXBC MD5 Checksum ----

const MD5_INIT_STATE: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

const MD5_SHIFTS: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76a_a478,
    0xe8c7_b756,
    0x2420_70db,
    0xc1bd_ceee,
    0xf57c_0faf,
    0x4787_c62a,
    0xa830_4613,
    0xfd46_9501,
    0x6980_98d8,
    0x8b44_f7af,
    0xffff_5bb1,
    0x895c_d7be,
    0x6b90_1122,
    0xfd98_7193,
    0xa679_438e,
    0x49b4_0821,
    0xf61e_2562,
    0xc040_b340,
    0x265e_5a51,
    0xe9b6_c7aa,
    0xd62f_105d,
    0x0244_1453,
    0xd8a1_e681,
    0xe7d3_fbc8,
    0x21e1_cde6,
    0xc337_07d6,
    0xf4d5_0d87,
    0x455a_14ed,
    0xa9e3_e905,
    0xfcef_a3f8,
    0x676f_02d9,
    0x8d2a_4c8a,
    0xfffa_3942,
    0x8771_f681,
    0x6d9d_6122,
    0xfde5_380c,
    0xa4be_ea44,
    0x4bde_cfa9,
    0xf6bb_4b60,
    0xbebf_bc70,
    0x289b_7ec6,
    0xeaa1_27fa,
    0xd4ef_3085,
    0x0488_1d05,
    0xd9d4_d039,
    0xe6db_99e5,
    0x1fa2_7cf8,
    0xc4ac_5665,
    0xf429_2244,
    0x432a_ff97,
    0xab94_23a7,
    0xfc93_a039,
    0x655b_59c3,
    0x8f0c_cc92,
    0xffef_f47d,
    0x8584_5dd1,
    0x6fa8_7e4f,
    0xfe2c_e6e0,
    0xa301_4314,
    0x4e08_11a1,
    0xf753_7e82,
    0xbd3a_f235,
    0x2ad7_d2bb,
    0xeb86_d391,
];

fn md5_transform(state: &mut [u32; 4], block: &[u8; 64]) {
    let mut m = [0u32; 16];
    for (i, slot) in m.iter_mut().enumerate() {
        let off = i * 4;
        *slot = u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    let [mut a, mut b, mut c, mut d] = *state;
    for i in 0..64 {
        let (f, g) = match i {
            0..=15 => ((b & c) | ((!b) & d), i),
            16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
            32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | (!d)), (7 * i) % 16),
        };
        let sum = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]);
        let next_b = b.wrapping_add(sum.rotate_left(MD5_SHIFTS[i]));
        a = d;
        d = c;
        c = b;
        b = next_b;
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

fn md5_with_dxbc_mode(data: &[u8], dxbc_mode: bool) -> [u8; 16] {
    let mut state = MD5_INIT_STATE;
    let chunks = data.chunks_exact(64);
    let rem_slice = chunks.remainder();
    for chunk in chunks {
        let mut block = [0u8; 64];
        block.copy_from_slice(chunk);
        md5_transform(&mut state, &block);
    }

    let rem = rem_slice.len();
    let mut tail = [0u8; 64];
    tail[..rem].copy_from_slice(rem_slice);
    tail[rem] = 0x80;

    if rem >= 56 {
        md5_transform(&mut state, &tail);
        tail = [0u8; 64];
    }

    if dxbc_mode {
        // Microsoft DXBC checksum quirk: word 14 stores low 32-bit bit length (`len * 8`),
        // and word 15 stores `((num_bits >> 2) | 1)`.
        let num_bits = (data.len() as u32).wrapping_mul(8);
        let hi = (num_bits >> 2) | 1;
        tail[56..60].copy_from_slice(&num_bits.to_le_bytes());
        tail[60..64].copy_from_slice(&hi.to_le_bytes());
    } else {
        let bit_len = (data.len() as u64).wrapping_mul(8);
        tail[56..64].copy_from_slice(&bit_len.to_le_bytes());
    }
    md5_transform(&mut state, &tail);

    let mut digest = [0u8; 16];
    for (i, w) in state.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    digest
}

/// Standard RFC 1321 MD5 digest.
#[must_use]
pub fn md5_rfc1321(data: &[u8]) -> [u8; 16] {
    md5_with_dxbc_mode(data, false)
}

/// Computes the 16-byte Microsoft DXBC MD5 checksum over container bytes after `[0..20]`
/// (i.e. `&container[20..total_size]`).
#[must_use]
pub fn compute_dxbc_md5(body_after_digest: &[u8]) -> [u8; 16] {
    md5_with_dxbc_mode(body_after_digest, true)
}

/// Checks whether a DXBC container's embedded `[4..20]` checksum matches `compute_dxbc_md5`.
#[must_use]
pub fn verify_dxbc_md5(container: &[u8]) -> bool {
    let Ok(view) = parse_dxbc_view(container) else {
        return false;
    };
    let total = view.total_size as usize;
    compute_dxbc_md5(&container[20..total]) == view.md5_digest
}

// ---- DXBC Container Parser & Builder ----

/// Zero-copy view of one chunk inside a validated DXBC container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcChunkRef<'a> {
    pub fourcc: [u8; 4],
    pub offset: u32,
    pub payload: &'a [u8],
}

/// Zero-copy validated DXBC container header and chunk directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxbcContainerView<'a> {
    pub md5_digest: [u8; 16],
    pub version_major: u16,
    pub version_minor: u16,
    pub total_size: u32,
    pub chunks: Vec<DxbcChunkRef<'a>>,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let arr: [u8; 2] = bytes.get(off..end)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let arr: [u8; 8] = bytes.get(off..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn read_cstr_bounded(bytes: &[u8], off: usize, max_len: usize) -> Option<String> {
    let tail = bytes.get(off..)?;
    let scan_len = tail.len().min(max_len);
    let nul_pos = tail[..scan_len].iter().position(|&b| b == 0)?;
    Some(String::from_utf8_lossy(&tail[..nul_pos]).into_owned())
}

/// Parses and strictly bounds-checks a DXBC container byte slice with zero panics.
pub fn parse_dxbc_view(bytes: &[u8]) -> Result<DxbcContainerView<'_>, i32> {
    if bytes.len() < DXBC_HEADER_BYTES || bytes.len() > D3DCOMPILER_MAX_BLOB_BYTES {
        return Err(E_INVALIDARG);
    }
    if bytes[0..4] != DXBC_MAGIC {
        return Err(E_INVALIDARG);
    }

    let mut md5_digest = [0u8; 16];
    md5_digest.copy_from_slice(&bytes[4..20]);
    let version_major = read_u16_le(bytes, 20).ok_or(E_INVALIDARG)?;
    let version_minor = read_u16_le(bytes, 22).ok_or(E_INVALIDARG)?;
    let total_size = read_u32_le(bytes, 24).ok_or(E_INVALIDARG)?;
    let chunk_count = read_u32_le(bytes, 28).ok_or(E_INVALIDARG)? as usize;

    let total_usize = total_size as usize;
    if total_usize < DXBC_HEADER_BYTES || total_usize > bytes.len() {
        return Err(E_INVALIDARG);
    }
    if chunk_count > D3DCOMPILER_MAX_DXBC_CHUNKS {
        return Err(E_INVALIDARG);
    }
    let table_end = chunk_count
        .checked_mul(4)
        .and_then(|v| DXBC_HEADER_BYTES.checked_add(v))
        .ok_or(E_INVALIDARG)?;
    if table_end > total_usize {
        return Err(E_INVALIDARG);
    }

    let bounded = &bytes[..total_usize];
    let max_chunk_span = total_usize - table_end;
    let mut cumulative_chunk_span = 0usize;
    let mut chunks = Vec::with_capacity(chunk_count);
    let mut intervals = Vec::with_capacity(chunk_count);
    for idx in 0..chunk_count {
        let off = read_u32_le(bounded, DXBC_HEADER_BYTES + idx * 4).ok_or(E_INVALIDARG)?;
        let off_usize = off as usize;
        let hdr_end = off_usize.checked_add(8).ok_or(E_INVALIDARG)?;
        if off_usize < table_end || hdr_end > total_usize {
            return Err(E_INVALIDARG);
        }
        let fourcc: [u8; 4] = bounded
            .get(off_usize..off_usize + 4)
            .and_then(|s| s.try_into().ok())
            .ok_or(E_INVALIDARG)?;
        let chunk_size = read_u32_le(bounded, off_usize + 4).ok_or(E_INVALIDARG)? as usize;
        let payload_end = hdr_end.checked_add(chunk_size).ok_or(E_INVALIDARG)?;
        if payload_end > total_usize {
            return Err(E_INVALIDARG);
        }
        // Guard against overlapping-chunk amplification bombs (256 aliases of the same payload).
        let entry_span = 8usize.checked_add(chunk_size).ok_or(E_INVALIDARG)?;
        cumulative_chunk_span = cumulative_chunk_span
            .checked_add(entry_span)
            .ok_or(E_INVALIDARG)?;
        if cumulative_chunk_span > max_chunk_span {
            return Err(E_INVALIDARG);
        }
        intervals.push((off_usize, payload_end));
        let payload = bounded.get(hdr_end..payload_end).ok_or(E_INVALIDARG)?;
        chunks.push(DxbcChunkRef {
            fourcc,
            offset: off,
            payload,
        });
    }
    if intervals.len() > 1 {
        intervals.sort_unstable_by_key(|&(start, _)| start);
        for pair in intervals.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(E_INVALIDARG);
            }
        }
    }

    Ok(DxbcContainerView {
        md5_digest,
        version_major,
        version_minor,
        total_size,
        chunks,
    })
}

/// Finds the first chunk matching `fourcc` inside a parsed DXBC view.
#[must_use]
pub fn find_dxbc_chunk<'a>(view: &DxbcContainerView<'a>, fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    view.chunks
        .iter()
        .find(|c| &c.fourcc == fourcc)
        .map(|c| c.payload)
}

/// Validates a DXBC container and returns the payload of the first chunk matching `fourcc`.
pub fn extract_dxbc_chunk<'a>(bytes: &'a [u8], fourcc: &[u8; 4]) -> Result<Option<&'a [u8]>, i32> {
    let view = parse_dxbc_view(bytes)?;
    Ok(find_dxbc_chunk(&view, fourcc))
}

/// Rebuilds a valid DXBC container from `(fourcc, payload)` pairs with updated chunk offsets,
/// total size, and matching Microsoft DXBC MD5 checksum.
pub fn build_dxbc_container_md5(
    version_major: u16,
    version_minor: u16,
    chunks: &[(&[u8; 4], &[u8])],
) -> Result<Vec<u8>, i32> {
    if chunks.len() > D3DCOMPILER_MAX_DXBC_CHUNKS {
        return Err(E_INVALIDARG);
    }
    let table_end = chunks
        .len()
        .checked_mul(4)
        .and_then(|v| DXBC_HEADER_BYTES.checked_add(v))
        .ok_or(E_OUTOFMEMORY)?;
    let mut cursor = table_end;
    let mut offsets = Vec::with_capacity(chunks.len());
    for &(_fourcc, payload) in chunks {
        let off_u32 = u32::try_from(cursor).map_err(|_| E_OUTOFMEMORY)?;
        offsets.push(off_u32);
        cursor = cursor
            .checked_add(8)
            .and_then(|v| v.checked_add(payload.len()))
            .ok_or(E_OUTOFMEMORY)?;
    }
    if cursor > D3DCOMPILER_MAX_BLOB_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    let total_size_u32 = u32::try_from(cursor).map_err(|_| E_OUTOFMEMORY)?;
    let chunk_count_u32 = u32::try_from(chunks.len()).map_err(|_| E_INVALIDARG)?;

    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(&DXBC_MAGIC);
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&version_major.to_le_bytes());
    out.extend_from_slice(&version_minor.to_le_bytes());
    out.extend_from_slice(&total_size_u32.to_le_bytes());
    out.extend_from_slice(&chunk_count_u32.to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for &(fourcc, payload) in chunks {
        out.extend_from_slice(fourcc);
        let len_u32 = u32::try_from(payload.len()).map_err(|_| E_OUTOFMEMORY)?;
        out.extend_from_slice(&len_u32.to_le_bytes());
        out.extend_from_slice(payload);
    }

    let checksum = compute_dxbc_md5(&out[20..]);
    out[4..20].copy_from_slice(&checksum);
    Ok(out)
}

fn find_first_matching_chunk<'a>(
    view: &'a DxbcContainerView<'a>,
    candidates: &[&[u8; 4]],
) -> Option<(&'a [u8; 4], &'a [u8])> {
    for &fourcc in candidates {
        if let Some(c) = view.chunks.iter().find(|c| &c.fourcc == fourcc) {
            return Some((&c.fourcc, c.payload));
        }
    }
    None
}

/// Extracts a `D3D_BLOB_PART` byte payload from a DXBC container (pure-Rust core for `D3DGetBlobPart`).
pub fn get_dxbc_blob_part_bytes(src: &[u8], part: u32, flags: u32) -> Result<Vec<u8>, i32> {
    if flags != 0 {
        return Err(E_INVALIDARG);
    }
    let view = parse_dxbc_view(src)?;
    let input_sig = find_first_matching_chunk(&view, &[b"ISG1", b"ISGN"]);
    let output_sig = find_first_matching_chunk(&view, &[b"OSG1", b"OSG5", b"OSGN"]);
    let patch_sig = find_first_matching_chunk(&view, &[b"PSG1", b"PCSG"]);

    match part {
        D3D_BLOB_INPUT_SIGNATURE_BLOB => {
            let (tag, data) = input_sig.ok_or(E_FAIL)?;
            build_dxbc_container_md5(view.version_major, view.version_minor, &[(tag, data)])
        }
        D3D_BLOB_OUTPUT_SIGNATURE_BLOB => {
            let (tag, data) = output_sig.ok_or(E_FAIL)?;
            build_dxbc_container_md5(view.version_major, view.version_minor, &[(tag, data)])
        }
        D3D_BLOB_INPUT_AND_OUTPUT_SIGNATURE_BLOB => {
            let in_chunk = input_sig.ok_or(E_FAIL)?;
            let out_chunk = output_sig.ok_or(E_FAIL)?;
            build_dxbc_container_md5(
                view.version_major,
                view.version_minor,
                &[in_chunk, out_chunk],
            )
        }
        D3D_BLOB_PATCH_CONSTANT_SIGNATURE_BLOB => {
            let (tag, data) = patch_sig.ok_or(E_FAIL)?;
            build_dxbc_container_md5(view.version_major, view.version_minor, &[(tag, data)])
        }
        D3D_BLOB_ALL_SIGNATURE_BLOB => {
            let mut sigs = Vec::with_capacity(3);
            if let Some(c) = input_sig {
                sigs.push(c);
            }
            if let Some(c) = output_sig {
                sigs.push(c);
            }
            if let Some(c) = patch_sig {
                sigs.push(c);
            }
            if sigs.is_empty() {
                return Err(E_FAIL);
            }
            build_dxbc_container_md5(view.version_major, view.version_minor, &sigs)
        }
        D3D_BLOB_ROOT_SIGNATURE => {
            let rts = find_dxbc_chunk(&view, b"RTS0").ok_or(E_FAIL)?;
            build_dxbc_container_md5(view.version_major, view.version_minor, &[(b"RTS0", rts)])
        }
        D3D_BLOB_DEBUG_INFO => find_dxbc_chunk(&view, b"SDBG")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_LEGACY_SHADER => find_dxbc_chunk(&view, b"Aon9")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_XNA_PREPASS_SHADER => find_dxbc_chunk(&view, b"XNAP")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_XNA_SHADER => find_dxbc_chunk(&view, b"XNAS")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_PDB => find_first_matching_chunk(&view, &[b"SPDB", b"PDBI"])
            .map(|(_, data)| data.to_owned())
            .ok_or(E_FAIL),
        D3D_BLOB_PRIVATE_DATA => find_dxbc_chunk(&view, b"PRIV")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_DEBUG_NAME => find_dxbc_chunk(&view, b"ILDN")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_TEST_ALTERNATE_SHADER => find_dxbc_chunk(&view, b"TALT")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_TEST_COMPILE_DETAILS => find_dxbc_chunk(&view, b"TCMP")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_TEST_COMPILE_PERF => find_dxbc_chunk(&view, b"TPRF")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        D3D_BLOB_TEST_COMPILE_REPORT => find_dxbc_chunk(&view, b"TRPT")
            .map(ToOwned::to_owned)
            .ok_or(E_FAIL),
        _ => Err(E_INVALIDARG),
    }
}

fn should_strip_chunk(fourcc: &[u8; 4], strip_flags: u32) -> bool {
    if (strip_flags & D3DCOMPILER_STRIP_REFLECTION_DATA) != 0 && matches!(fourcc, b"RDEF" | b"STAT")
    {
        return true;
    }
    if (strip_flags & D3DCOMPILER_STRIP_DEBUG_INFO) != 0
        && matches!(fourcc, b"SDBG" | b"SPDB" | b"ILDN" | b"PDBI" | b"RDBG")
    {
        return true;
    }
    if (strip_flags & D3DCOMPILER_STRIP_TEST_BLOBS) != 0
        && matches!(fourcc, b"TALT" | b"TCMP" | b"TPRF" | b"TRPT")
    {
        return true;
    }
    if (strip_flags & D3DCOMPILER_STRIP_PRIVATE_DATA) != 0 && fourcc == b"PRIV" {
        return true;
    }
    if (strip_flags & D3DCOMPILER_STRIP_ROOT_SIGNATURE) != 0 && fourcc == b"RTS0" {
        return true;
    }
    false
}

/// Strips selected chunks from a DXBC container and rebuilds it with a valid DXBC MD5 checksum.
pub fn strip_dxbc_shader_bytes(src: &[u8], strip_flags: u32) -> Result<Vec<u8>, i32> {
    if (strip_flags & !D3DCOMPILER_STRIP_KNOWN_MASK) != 0 {
        return Err(E_INVALIDARG);
    }
    let view = parse_dxbc_view(src)?;
    let kept: Vec<(&[u8; 4], &[u8])> = view
        .chunks
        .iter()
        .filter(|c| !should_strip_chunk(&c.fourcc, strip_flags))
        .map(|c| (&c.fourcc, c.payload))
        .collect();
    build_dxbc_container_md5(view.version_major, view.version_minor, &kept)
}

// ---- `D3DReflect` C ABI Structs (`d3d12shader.h` / `d3d11shader.h`) ----

/// `D3D12_SIGNATURE_PARAMETER_DESC` / `D3D11_SIGNATURE_PARAMETER_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3dSignatureParameterDesc {
    pub semantic_name: *const u8,
    pub semantic_index: u32,
    pub register: u32,
    pub system_value_type: u32,
    pub component_type: u32,
    pub mask: u8,
    pub read_write_mask: u8,
    pub stream: u32,
    pub min_precision: u32,
}

/// `D3D12_SHADER_BUFFER_DESC` / `D3D11_SHADER_BUFFER_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3dShaderBufferDesc {
    pub name: *const u8,
    pub buffer_type: u32,
    pub variables: u32,
    pub size: u32,
    pub u_flags: u32,
}

/// `D3D11_SHADER_INPUT_BIND_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d11ShaderInputBindDesc {
    pub name: *const u8,
    pub input_type: u32,
    pub bind_point: u32,
    pub bind_count: u32,
    pub u_flags: u32,
    pub return_type: u32,
    pub dimension: u32,
    pub num_samples: u32,
}

/// `D3D12_SHADER_INPUT_BIND_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3d12ShaderInputBindDesc {
    pub name: *const u8,
    pub input_type: u32,
    pub bind_point: u32,
    pub bind_count: u32,
    pub u_flags: u32,
    pub return_type: u32,
    pub dimension: u32,
    pub num_samples: u32,
    pub space: u32,
    pub u_id: u32,
}

/// `D3D12_SHADER_DESC` / `D3D11_SHADER_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct D3dShaderDesc {
    pub version: u32,
    pub creator: *const u8,
    pub flags: u32,
    pub constant_buffers: u32,
    pub bound_resources: u32,
    pub input_parameters: u32,
    pub output_parameters: u32,
    pub instruction_count: u32,
    pub temp_register_count: u32,
    pub temp_array_count: u32,
    pub def_count: u32,
    pub dcl_count: u32,
    pub texture_normal_instructions: u32,
    pub texture_load_instructions: u32,
    pub texture_comp_instructions: u32,
    pub texture_bias_instructions: u32,
    pub texture_gradient_instructions: u32,
    pub float_instruction_count: u32,
    pub int_instruction_count: u32,
    pub uint_instruction_count: u32,
    pub static_flow_control_count: u32,
    pub dynamic_flow_control_count: u32,
    pub macro_instruction_count: u32,
    pub array_instruction_count: u32,
    pub cut_instruction_count: u32,
    pub emit_instruction_count: u32,
    pub gs_output_topology: u32,
    pub gs_max_output_vertex_count: u32,
    pub input_primitive: u32,
    pub patch_constant_parameters: u32,
    pub c_gs_instance_count: u32,
    pub c_control_points: u32,
    pub hs_output_primitive: u32,
    pub hs_partitioning: u32,
    pub tessellator_domain: u32,
    pub c_barrier_instructions: u32,
    pub c_interlocked_instructions: u32,
    pub c_texture_store_instructions: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<D3dSignatureParameterDesc>() == 40);
    assert!(size_of::<D3dShaderBufferDesc>() == 24);
    assert!(size_of::<D3d11ShaderInputBindDesc>() == 40);
    assert!(size_of::<D3d12ShaderInputBindDesc>() == 48);
    assert!(size_of::<D3dShaderDesc>() == 160);
};

// ---- Pure-Rust DXBC Reflection Parser ----

#[derive(Debug, Clone)]
struct ParsedSigParam {
    semantic_name: CString,
    semantic_index: u32,
    register: u32,
    system_value_type: u32,
    component_type: u32,
    mask: u8,
    read_write_mask: u8,
    stream: u32,
    min_precision: u32,
}

#[derive(Debug, Clone)]
struct ParsedConstBuffer {
    name: CString,
    buffer_type: u32,
    variables: u32,
    size_bytes: u32,
    flags: u32,
}

#[derive(Debug, Clone)]
struct ParsedResourceBinding {
    name: CString,
    input_type: u32,
    bind_point: u32,
    bind_count: u32,
    flags: u32,
    return_type: u32,
    dimension: u32,
    num_samples: u32,
    space: u32,
    u_id: u32,
}

#[derive(Debug, Default, Clone)]
struct ParsedShaderStats {
    instruction_count: u32,
    temp_register_count: u32,
    temp_array_count: u32,
    def_count: u32,
    dcl_count: u32,
    texture_normal_instructions: u32,
    texture_load_instructions: u32,
    texture_comp_instructions: u32,
    texture_bias_instructions: u32,
    texture_gradient_instructions: u32,
    float_instruction_count: u32,
    int_instruction_count: u32,
    uint_instruction_count: u32,
    static_flow_control_count: u32,
    dynamic_flow_control_count: u32,
    macro_instruction_count: u32,
    array_instruction_count: u32,
    cut_instruction_count: u32,
    emit_instruction_count: u32,
    gs_output_topology: u32,
    gs_max_output_vertex_count: u32,
    input_primitive: u32,
    c_gs_instance_count: u32,
    c_control_points: u32,
    hs_output_primitive: u32,
    hs_partitioning: u32,
    tessellator_domain: u32,
    c_barrier_instructions: u32,
    c_interlocked_instructions: u32,
    c_texture_store_instructions: u32,
}

#[derive(Debug, Default)]
struct ParsedSm5Metrics {
    version: Option<u32>,
    stats: ParsedShaderStats,
    mov_count: u32,
    movc_count: u32,
    conversion_count: u32,
    bitwise_count: u32,
    is_sample_freq: bool,
    thread_group_size: [u32; 3],
}

#[derive(Debug)]
struct ShaderReflectionState {
    version: u32,
    creator: CString,
    flags: u32,
    input_params: Vec<ParsedSigParam>,
    output_params: Vec<ParsedSigParam>,
    patch_constant_params: Vec<ParsedSigParam>,
    constant_buffers: Vec<ParsedConstBuffer>,
    resource_bindings: Vec<ParsedResourceBinding>,
    stats: ParsedShaderStats,
    mov_count: u32,
    movc_count: u32,
    conversion_count: u32,
    bitwise_count: u32,
    is_sample_freq: bool,
    min_feature_level: u32,
    thread_group_size: [u32; 3],
    requires_flags: u64,
}

fn sanitize_cstr(s: &str) -> CString {
    let clean: String = s.chars().map(|c| if c == '\0' { ' ' } else { c }).collect();
    CString::new(clean).unwrap_or_default()
}

fn parse_sig_chunk(payload: &[u8], stride: usize) -> Result<Vec<ParsedSigParam>, i32> {
    if payload.len() < 8 {
        return Err(E_INVALIDARG);
    }
    let elem_count = read_u32_le(payload, 0).ok_or(E_INVALIDARG)? as usize;
    let header_off = read_u32_le(payload, 4).ok_or(E_INVALIDARG)? as usize;
    if elem_count == 0 {
        return Ok(Vec::new());
    }
    if elem_count > MAX_SIG_ELEMENTS || header_off < 8 || header_off > payload.len() {
        return Err(E_INVALIDARG);
    }
    let extra_prefix = match stride {
        28 | 32 => 4usize,
        _ => 0usize,
    };
    let table_end = elem_count
        .checked_mul(stride)
        .and_then(|v| header_off.checked_add(v))
        .ok_or(E_INVALIDARG)?;
    if table_end > payload.len() {
        return Err(E_INVALIDARG);
    }

    let mut out = Vec::with_capacity(elem_count);
    for idx in 0..elem_count {
        let entry_start = header_off + idx * stride;
        let stream = if extra_prefix == 4 {
            read_u32_le(payload, entry_start).ok_or(E_INVALIDARG)?
        } else {
            0
        };
        let base = entry_start + extra_prefix;
        let name_off = read_u32_le(payload, base).ok_or(E_INVALIDARG)? as usize;
        let semantic_name = read_cstr_bounded(payload, name_off, 1024).ok_or(E_INVALIDARG)?;
        let semantic_index = read_u32_le(payload, base + 4).ok_or(E_INVALIDARG)?;
        let system_value_type = read_u32_le(payload, base + 8).ok_or(E_INVALIDARG)?;
        let component_type = read_u32_le(payload, base + 12).ok_or(E_INVALIDARG)?;
        let register = read_u32_le(payload, base + 16).ok_or(E_INVALIDARG)?;
        let mask = *payload.get(base + 20).ok_or(E_INVALIDARG)?;
        let read_write_mask = *payload.get(base + 21).ok_or(E_INVALIDARG)?;
        let min_precision = if stride == 32 {
            read_u32_le(payload, entry_start + 28).ok_or(E_INVALIDARG)?
        } else {
            0
        };
        out.push(ParsedSigParam {
            semantic_name: sanitize_cstr(&semantic_name),
            semantic_index,
            register,
            system_value_type,
            component_type,
            mask,
            read_write_mask,
            stream,
            min_precision,
        });
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
fn parse_rdef_chunk(
    payload: &[u8],
) -> Result<
    (
        u32,
        u32,
        String,
        Vec<ParsedConstBuffer>,
        Vec<ParsedResourceBinding>,
    ),
    i32,
> {
    if payload.len() < 28 {
        return Err(E_INVALIDARG);
    }
    let cb_count = read_u32_le(payload, 0).ok_or(E_INVALIDARG)? as usize;
    let cb_offset = read_u32_le(payload, 4).ok_or(E_INVALIDARG)? as usize;
    let rb_count = read_u32_le(payload, 8).ok_or(E_INVALIDARG)? as usize;
    let rb_offset = read_u32_le(payload, 12).ok_or(E_INVALIDARG)? as usize;
    let target_ver = read_u32_le(payload, 16).ok_or(E_INVALIDARG)?;
    let flags = read_u32_le(payload, 20).ok_or(E_INVALIDARG)?;
    let creator_offset = read_u32_le(payload, 24).ok_or(E_INVALIDARG)? as usize;

    if cb_count > MAX_RDEF_ENTRIES || rb_count > MAX_RDEF_ENTRIES {
        return Err(E_INVALIDARG);
    }

    let prog_type = (target_ver >> 16) & 0xFFFF;
    let major = (target_ver >> 8) & 0xFF;
    let minor = target_ver & 0xFF;
    let api_version = (prog_type << 16) | ((major & 0xF) << 4) | (minor & 0xF);

    let creator = if creator_offset > 0 {
        read_cstr_bounded(payload, creator_offset, 1024).ok_or(E_INVALIDARG)?
    } else {
        String::new()
    };

    let is_rd11_extended = (major > 5 || (major == 5 && minor >= 1))
        && payload.len() >= 60
        && payload.get(28..32) == Some(b"RD11");
    let rb_stride = if is_rd11_extended { 40usize } else { 32usize };
    let min_table_off = if is_rd11_extended { 60usize } else { 28usize };

    let mut cbs = Vec::new();
    if cb_count > 0 {
        let cb_end = cb_count
            .checked_mul(24)
            .and_then(|v| cb_offset.checked_add(v))
            .ok_or(E_INVALIDARG)?;
        if cb_offset < min_table_off || cb_end > payload.len() {
            return Err(E_INVALIDARG);
        }
        cbs.reserve_exact(cb_count);
        for i in 0..cb_count {
            let base = cb_offset + i * 24;
            let name_off = read_u32_le(payload, base).ok_or(E_INVALIDARG)? as usize;
            let name = read_cstr_bounded(payload, name_off, 1024).ok_or(E_INVALIDARG)?;
            cbs.push(ParsedConstBuffer {
                name: sanitize_cstr(&name),
                buffer_type: read_u32_le(payload, base + 4).ok_or(E_INVALIDARG)?,
                variables: read_u32_le(payload, base + 8).ok_or(E_INVALIDARG)?,
                size_bytes: read_u32_le(payload, base + 16).ok_or(E_INVALIDARG)?,
                flags: read_u32_le(payload, base + 20).ok_or(E_INVALIDARG)?,
            });
        }
    }

    let mut rbs = Vec::new();
    if rb_count > 0 {
        let rb_end = rb_count
            .checked_mul(rb_stride)
            .and_then(|v| rb_offset.checked_add(v))
            .ok_or(E_INVALIDARG)?;
        if rb_offset < min_table_off || rb_end > payload.len() {
            return Err(E_INVALIDARG);
        }
        rbs.reserve_exact(rb_count);
        for i in 0..rb_count {
            let base = rb_offset + i * rb_stride;
            let name_off = read_u32_le(payload, base).ok_or(E_INVALIDARG)? as usize;
            let name = read_cstr_bounded(payload, name_off, 1024).ok_or(E_INVALIDARG)?;
            let bind_point = read_u32_le(payload, base + 20).ok_or(E_INVALIDARG)?;
            let (space, u_id) = if is_rd11_extended {
                (
                    read_u32_le(payload, base + 32).ok_or(E_INVALIDARG)?,
                    read_u32_le(payload, base + 36).ok_or(E_INVALIDARG)?,
                )
            } else {
                (0, bind_point)
            };
            rbs.push(ParsedResourceBinding {
                name: sanitize_cstr(&name),
                input_type: read_u32_le(payload, base + 4).ok_or(E_INVALIDARG)?,
                return_type: read_u32_le(payload, base + 8).ok_or(E_INVALIDARG)?,
                dimension: read_u32_le(payload, base + 12).ok_or(E_INVALIDARG)?,
                num_samples: read_u32_le(payload, base + 16).ok_or(E_INVALIDARG)?,
                bind_point,
                bind_count: read_u32_le(payload, base + 24).ok_or(E_INVALIDARG)?,
                flags: read_u32_le(payload, base + 28).ok_or(E_INVALIDARG)?,
                space,
                u_id,
            });
        }
    }

    Ok((api_version, flags, creator, cbs, rbs))
}

fn parse_stat_chunk(payload: &[u8]) -> Result<ParsedShaderStats, i32> {
    if payload.len() < 116 {
        return Err(E_INVALIDARG);
    }
    let w = |idx: usize| -> u32 { read_u32_le(payload, idx * 4).unwrap_or(0) };
    Ok(ParsedShaderStats {
        instruction_count: w(0),
        temp_register_count: w(1),
        temp_array_count: w(2),
        def_count: w(3),
        dcl_count: w(4),
        texture_normal_instructions: w(5),
        texture_load_instructions: w(6),
        texture_comp_instructions: w(7),
        texture_bias_instructions: w(8),
        texture_gradient_instructions: w(9),
        float_instruction_count: w(10),
        int_instruction_count: w(11),
        uint_instruction_count: w(12),
        static_flow_control_count: w(13),
        dynamic_flow_control_count: w(14),
        macro_instruction_count: w(15),
        array_instruction_count: w(16),
        cut_instruction_count: w(17),
        emit_instruction_count: w(18),
        gs_output_topology: w(19),
        gs_max_output_vertex_count: w(20),
        input_primitive: w(21),
        c_gs_instance_count: w(22),
        c_control_points: w(23),
        hs_output_primitive: w(24),
        hs_partitioning: w(25),
        tessellator_domain: w(26),
        c_barrier_instructions: w(27),
        c_interlocked_instructions: w(28),
        c_texture_store_instructions: w(29),
    })
}

fn parse_sm5_metrics(payload: &[u8]) -> Result<ParsedSm5Metrics, i32> {
    if payload.len() < 8 || (payload.len() % 4) != 0 {
        return Err(E_INVALIDARG);
    }
    let word_count = payload.len() / 4;
    let ver = read_u32_le(payload, 0).ok_or(E_INVALIDARG)?;
    let declared_len = read_u32_le(payload, 4).ok_or(E_INVALIDARG)? as usize;
    if declared_len < 2 || declared_len > word_count {
        return Err(E_INVALIDARG);
    }

    let mut out = ParsedSm5Metrics {
        version: Some(ver),
        ..ParsedSm5Metrics::default()
    };

    let mut pc = 2usize;
    let mut visited = 0usize;
    while pc < declared_len {
        if visited >= MAX_SM5_INSTRUCTIONS {
            return Err(E_INVALIDARG);
        }
        visited += 1;
        let op_tok =
            read_u32_le(payload, pc.checked_mul(4).ok_or(E_INVALIDARG)?).ok_or(E_INVALIDARG)?;
        let raw_opcode = (op_tok & 0x7FF) as u16;
        let mut inst_len = ((op_tok >> 24) & 0x7F) as usize;
        if raw_opcode == 0x6B && inst_len == 0 {
            let next_off = pc
                .checked_add(1)
                .and_then(|v| v.checked_mul(4))
                .ok_or(E_INVALIDARG)?;
            inst_len = read_u32_le(payload, next_off).ok_or(E_INVALIDARG)? as usize;
            let next_pc = pc.checked_add(inst_len).ok_or(E_INVALIDARG)?;
            if inst_len < 2 || next_pc > declared_len {
                return Err(E_INVALIDARG);
            }
            out.stats.def_count = out.stats.def_count.saturating_add(1);
            pc = next_pc;
            continue;
        }
        let next_pc = pc.checked_add(inst_len).ok_or(E_INVALIDARG)?;
        if inst_len == 0 || next_pc > declared_len {
            return Err(E_INVALIDARG);
        }

        match raw_opcode {
            // Dcl declarations (`dcl_*`)
            0x58..=0x6A | 0x71..=0x74 | 0x8F | 0x93..=0xA2 | 0xCE => {
                out.stats.dcl_count = out.stats.dcl_count.saturating_add(1);
                match raw_opcode {
                    0x68 if inst_len >= 2 => {
                        out.stats.temp_register_count =
                            read_u32_le(payload, (pc + 1) * 4).unwrap_or(0);
                    }
                    0x9B if inst_len >= 4 => {
                        out.thread_group_size = [
                            read_u32_le(payload, (pc + 1) * 4).unwrap_or(0),
                            read_u32_le(payload, (pc + 2) * 4).unwrap_or(0),
                            read_u32_le(payload, (pc + 3) * 4).unwrap_or(0),
                        ];
                    }
                    0x62..=0x64 => {
                        // `dcl_input_ps`: interpolation mode bits [12:11] / [14:11]: sample-freq modes 4 or 5.
                        let interp = (op_tok >> 11) & 0xF;
                        if interp == 4 || interp == 5 {
                            out.is_sample_freq = true;
                        }
                    }
                    0x5C if inst_len >= 1 => {
                        out.stats.gs_output_topology = (op_tok >> 11) & 0x3F;
                    }
                    0x5D if inst_len >= 1 => {
                        out.stats.input_primitive = (op_tok >> 11) & 0x3F;
                    }
                    0x5E if inst_len >= 2 => {
                        out.stats.gs_max_output_vertex_count =
                            read_u32_le(payload, (pc + 1) * 4).unwrap_or(0);
                    }
                    0x93..=0x94 => {
                        out.stats.c_control_points = (op_tok >> 11) & 0x3F;
                    }
                    0x95 => {
                        out.stats.tessellator_domain = (op_tok >> 11) & 0xF;
                    }
                    0x96 => {
                        out.stats.hs_partitioning = (op_tok >> 11) & 0xF;
                    }
                    0x97 => {
                        out.stats.hs_output_primitive = (op_tok >> 11) & 0xF;
                    }
                    _ => {}
                }
            }
            _ => {
                out.stats.instruction_count = out.stats.instruction_count.saturating_add(1);
                match raw_opcode {
                    0x36 => out.mov_count = out.mov_count.saturating_add(1),
                    0x37 => out.movc_count = out.movc_count.saturating_add(1),
                    0x1B | 0x1C | 0x2B | 0x56 => {
                        out.conversion_count = out.conversion_count.saturating_add(1);
                    }
                    0x01 | 0x29 | 0x2A | 0x3B | 0x3C | 0x55 | 0x57 | 0x86..=0x8D => {
                        out.bitwise_count = out.bitwise_count.saturating_add(1);
                    }
                    _ => {}
                }
                match raw_opcode {
                    0x00
                    | 0x0E..=0x11
                    | 0x18..=0x1A
                    | 0x1D
                    | 0x2F
                    | 0x31..=0x34
                    | 0x38..=0x3A
                    | 0x40..=0x44
                    | 0x4B
                    | 0x4D
                    | 0x81 => {
                        out.stats.float_instruction_count =
                            out.stats.float_instruction_count.saturating_add(1);
                    }
                    0x1E | 0x20..=0x28 | 0x8B => {
                        out.stats.int_instruction_count =
                            out.stats.int_instruction_count.saturating_add(1);
                    }
                    0x4E..=0x54 | 0x55 | 0x8A | 0x8C | 0x8D => {
                        out.stats.uint_instruction_count =
                            out.stats.uint_instruction_count.saturating_add(1);
                    }
                    0x45 | 0x48 => {
                        out.stats.texture_normal_instructions =
                            out.stats.texture_normal_instructions.saturating_add(1);
                    }
                    0x46 | 0x47 => {
                        out.stats.texture_comp_instructions =
                            out.stats.texture_comp_instructions.saturating_add(1);
                    }
                    0x4A => {
                        out.stats.texture_bias_instructions =
                            out.stats.texture_bias_instructions.saturating_add(1);
                    }
                    0xA7 => {
                        out.stats.texture_load_instructions =
                            out.stats.texture_load_instructions.saturating_add(1);
                    }
                    0xA8 => {
                        out.stats.c_texture_store_instructions =
                            out.stats.c_texture_store_instructions.saturating_add(1);
                    }
                    0xBE => {
                        out.stats.c_barrier_instructions =
                            out.stats.c_barrier_instructions.saturating_add(1);
                    }
                    0x02 | 0x03 | 0x0B | 0x0C | 0x12 | 0x15 | 0x16 | 0x1F | 0x30 => {
                        out.stats.dynamic_flow_control_count =
                            out.stats.dynamic_flow_control_count.saturating_add(1);
                    }
                    0x09 | 0x76 => {
                        out.stats.cut_instruction_count =
                            out.stats.cut_instruction_count.saturating_add(1);
                    }
                    0x13 | 0x14 | 0x75 | 0x77 => {
                        out.stats.emit_instruction_count =
                            out.stats.emit_instruction_count.saturating_add(1);
                    }
                    _ => {}
                }
            }
        }
        pc = next_pc;
    }

    Ok(out)
}

fn feature_level_for_version(api_version: u32) -> u32 {
    let major = (api_version >> 4) & 0xF;
    let minor = api_version & 0xF;
    match (major, minor) {
        (0..=3, _) => 0x9100,
        (4, 0) => D3D_FEATURE_LEVEL_10_0,
        (4, _) => D3D_FEATURE_LEVEL_10_1,
        (5, 0) => D3D_FEATURE_LEVEL_11_0,
        (5, _) => D3D_FEATURE_LEVEL_11_1,
        _ => D3D_FEATURE_LEVEL_12_0,
    }
}

fn parse_dxbc_reflection(bytes: &[u8]) -> Result<ShaderReflectionState, i32> {
    let view = parse_dxbc_view(bytes)?;
    let input_chunk = find_first_matching_chunk(&view, &[b"ISG1", b"ISGN"]);
    let output_chunk = find_first_matching_chunk(&view, &[b"OSG1", b"OSG5", b"OSGN"]);
    let patch_chunk = find_first_matching_chunk(&view, &[b"PSG1", b"PCSG"]);
    let rdef_chunk = find_dxbc_chunk(&view, b"RDEF");
    let stat_chunk = find_dxbc_chunk(&view, b"STAT");
    let shex_chunk = find_first_matching_chunk(&view, &[b"SHEX", b"SHDR"]).map(|(_, d)| d);
    let dxil_chunk = find_dxbc_chunk(&view, b"DXIL");

    if input_chunk.is_none()
        && output_chunk.is_none()
        && patch_chunk.is_none()
        && rdef_chunk.is_none()
        && stat_chunk.is_none()
        && shex_chunk.is_none()
        && dxil_chunk.is_none()
    {
        return Err(E_INVALIDARG);
    }

    let input_params = match input_chunk {
        Some((tag, data)) => parse_sig_chunk(data, if tag == b"ISG1" { 32 } else { 24 })?,
        None => Vec::new(),
    };
    let output_params = match output_chunk {
        Some((tag, data)) => {
            let stride = match tag {
                b"OSG1" => 32,
                b"OSG5" => 28,
                _ => 24,
            };
            parse_sig_chunk(data, stride)?
        }
        None => Vec::new(),
    };
    let patch_constant_params = match patch_chunk {
        Some((tag, data)) => parse_sig_chunk(data, if tag == b"PSG1" { 32 } else { 24 })?,
        None => Vec::new(),
    };

    let (rdef_ver, rdef_flags, creator_str, constant_buffers, resource_bindings) = match rdef_chunk
    {
        Some(data) => {
            let (v, fl, cr, cbs, rbs) = parse_rdef_chunk(data)?;
            (Some(v), fl, cr, cbs, rbs)
        }
        None => (None, 0, String::new(), Vec::new(), Vec::new()),
    };

    let sm5_metrics = match shex_chunk {
        Some(data) => Some(parse_sm5_metrics(data)?),
        None => None,
    };

    let dxil_ver = match dxil_chunk {
        Some(d) => {
            if d.len() < 24 || d.get(8..12) != Some(b"DXIL") {
                return Err(E_INVALIDARG);
            }
            let ver = read_u32_le(d, 0).ok_or(E_INVALIDARG)?;
            let size_dwords = read_u32_le(d, 4).ok_or(E_INVALIDARG)? as usize;
            let bitcode_off = read_u32_le(d, 16).ok_or(E_INVALIDARG)? as usize;
            let bitcode_size = read_u32_le(d, 20).ok_or(E_INVALIDARG)? as usize;
            if size_dwords > 0 {
                let prog_bytes = size_dwords.checked_mul(4).ok_or(E_INVALIDARG)?;
                if prog_bytes > d.len() {
                    return Err(E_INVALIDARG);
                }
            }
            let bitcode_end = 8usize
                .checked_add(bitcode_off)
                .and_then(|v| v.checked_add(bitcode_size))
                .ok_or(E_INVALIDARG)?;
            if bitcode_end > d.len() {
                return Err(E_INVALIDARG);
            }
            Some(ver)
        }
        None => None,
    };

    let stats = if let Some(stat_data) = stat_chunk {
        parse_stat_chunk(stat_data)?
    } else if let Some(ref m) = sm5_metrics {
        m.stats.clone()
    } else {
        ParsedShaderStats::default()
    };

    let version = rdef_ver
        .or_else(|| sm5_metrics.as_ref().and_then(|m| m.version))
        .or(dxil_ver)
        .unwrap_or(0);

    let requires_flags = find_dxbc_chunk(&view, b"SFI0")
        .and_then(|d| read_u64_le(d, 0))
        .unwrap_or(0);

    let (mov_count, movc_count, conversion_count, bitwise_count, is_sample_freq, thread_group_size) =
        sm5_metrics.map_or((0, 0, 0, 0, false, [0; 3]), |m| {
            (
                m.mov_count,
                m.movc_count,
                m.conversion_count,
                m.bitwise_count,
                m.is_sample_freq,
                m.thread_group_size,
            )
        });

    Ok(ShaderReflectionState {
        version,
        creator: sanitize_cstr(&creator_str),
        flags: rdef_flags,
        input_params,
        output_params,
        patch_constant_params,
        constant_buffers,
        resource_bindings,
        stats,
        mov_count,
        movc_count,
        conversion_count,
        bitwise_count,
        is_sample_freq,
        min_feature_level: feature_level_for_version(version),
        thread_group_size,
        requires_flags,
    })
}

// ---- `D3DReflect` COM Objects & VTables ----

#[repr(C)]
struct SentinelVariableComObject {
    lp_vtbl: *const *const c_void,
    magic: u64,
}
// SAFETY: Sentinel contains only static immutable vtable pointer and magic tag.
unsafe impl Sync for SentinelVariableComObject {}

#[repr(C)]
struct SentinelTypeComObject {
    lp_vtbl: *const *const c_void,
    magic: u64,
}
// SAFETY: Sentinel contains only static immutable vtable pointer and magic tag.
unsafe impl Sync for SentinelTypeComObject {}

#[repr(C)]
struct ConstantBufferComObject {
    lp_vtbl: *const *const c_void,
    magic: u64,
    valid: bool,
    desc: D3dShaderBufferDesc,
}

// SAFETY: `ConstantBufferComObject` holds immutable descriptor metadata and static vtable ptr.
unsafe impl Send for ConstantBufferComObject {}
// SAFETY: Shared read-only COM wrapper methods do not mutate interior state.
unsafe impl Sync for ConstantBufferComObject {}

/// Standalone Win64 COM wrapper implementing `ID3D12ShaderReflection` or `ID3D11ShaderReflection`.
#[repr(C)]
pub struct ShaderReflectionComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    is_d3d12: bool,
    cb_objects: Box<[ConstantBufferComObject]>,
    state: Arc<ShaderReflectionState>,
}

// SAFETY: Reflection metadata and `Arc<ShaderReflectionState>` are thread-safe read-only after init.
unsafe impl Send for ShaderReflectionComObject {}
// SAFETY: Atomic refcounting + immutable reflection data are safe to share across threads.
unsafe impl Sync for ShaderReflectionComObject {}

impl Drop for ShaderReflectionComObject {
    fn drop(&mut self) {
        self.magic = 0;
    }
}

impl ShaderReflectionComObject {
    fn new(state: ShaderReflectionState, is_d3d12: bool) -> *mut Self {
        let state = Arc::new(state);
        let cb_objects: Vec<ConstantBufferComObject> = state
            .constant_buffers
            .iter()
            .map(|cb| ConstantBufferComObject {
                lp_vtbl: VTBL_SHADER_REFLECTION_CB.0.as_ptr(),
                magic: REFLECT_CB_COM_MAGIC,
                valid: true,
                desc: D3dShaderBufferDesc {
                    name: cb.name.as_ptr().cast::<u8>(),
                    buffer_type: cb.buffer_type,
                    variables: cb.variables,
                    size: cb.size_bytes,
                    u_flags: cb.flags,
                },
            })
            .collect();
        let lp_vtbl = if is_d3d12 {
            VTBL_ID3D12_SHADER_REFLECTION.0.as_ptr()
        } else {
            VTBL_ID3D11_SHADER_REFLECTION.0.as_ptr()
        };
        Box::into_raw(Box::new(Self {
            lp_vtbl,
            magic: REFLECT_COM_MAGIC,
            ref_count: AtomicU32::new(1),
            is_d3d12,
            cb_objects: cb_objects.into_boxed_slice(),
            state,
        }))
    }

    /// Current `IUnknown` reference count.
    #[must_use]
    pub fn current_ref_count(&self) -> u32 {
        self.ref_count.load(Ordering::Acquire)
    }
}

// Sentinel reflection objects (never freed, return `E_FAIL` on `GetDesc` for invalid lookups).
static INVALID_CB_SENTINEL: ConstantBufferComObject = ConstantBufferComObject {
    lp_vtbl: VTBL_SHADER_REFLECTION_CB.0.as_ptr(),
    magic: REFLECT_CB_COM_MAGIC,
    valid: false,
    desc: D3dShaderBufferDesc {
        name: ptr::null(),
        buffer_type: 0,
        variables: 0,
        size: 0,
        u_flags: 0,
    },
};

static INVALID_VAR_SENTINEL: SentinelVariableComObject = SentinelVariableComObject {
    lp_vtbl: VTBL_SHADER_REFLECTION_VAR.0.as_ptr(),
    magic: REFLECT_VAR_COM_MAGIC,
};

static INVALID_TYPE_SENTINEL: SentinelTypeComObject = SentinelTypeComObject {
    lp_vtbl: VTBL_SHADER_REFLECTION_TYPE.0.as_ptr(),
    magic: REFLECT_TYPE_COM_MAGIC,
};

unsafe fn valid_reflect<'a>(
    ptr: *mut ShaderReflectionComObject,
) -> Option<&'a ShaderReflectionComObject> {
    if !is_valid_guest_mut_ptr(ptr)
        || (ptr as usize) % std::mem::align_of::<ShaderReflectionComObject>() != 0
    {
        return None;
    }
    // SAFETY: Non-null aligned address above minimum guard page; verified via magic tag.
    let obj = unsafe { &*ptr };
    (obj.magic == REFLECT_COM_MAGIC).then_some(obj)
}

unsafe fn valid_cb_obj<'a>(
    ptr: *mut ConstantBufferComObject,
) -> Option<&'a ConstantBufferComObject> {
    if !is_valid_guest_mut_ptr(ptr)
        || (ptr as usize) % std::mem::align_of::<ConstantBufferComObject>() != 0
    {
        return None;
    }
    // SAFETY: Non-null aligned address above minimum guard page; verified via magic tag.
    let obj = unsafe { &*ptr };
    (obj.magic == REFLECT_CB_COM_MAGIC).then_some(obj)
}

unsafe fn reflect_qi_impl(
    this: *mut ShaderReflectionComObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_safe(riid) }) else {
        return E_INVALIDARG;
    };
    let supported = iid == IID_IUNKNOWN
        || (obj.is_d3d12 && iid == IID_ID3D12_SHADER_REFLECTION)
        || (!obj.is_d3d12 && iid == IID_ID3D11_SHADER_REFLECTION);
    if supported {
        saturating_add_ref(&obj.ref_count);
        // SAFETY: `ppv` was verified writable by `init_out_ptr`.
        unsafe { ptr::write_unaligned(ppv, this.cast::<c_void>()) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe fn reflect_add_ref_impl(this: *mut ShaderReflectionComObject) -> u32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return 0;
    };
    saturating_add_ref(&obj.ref_count)
}

unsafe fn reflect_release_impl(this: *mut ShaderReflectionComObject) -> u32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return 0;
    };
    let mut cur = obj.ref_count.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        match obj
            .ref_count
            .compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                if cur == 1 {
                    fence(Ordering::Acquire);
                    // SAFETY: Refcount reached zero; `this` was allocated via `Box::into_raw`.
                    unsafe { drop(Box::from_raw(this)) };
                    return 0;
                }
                return cur - 1;
            }
            Err(next) => cur = next,
        }
    }
}

unsafe fn reflect_get_desc_impl(
    this: *mut ShaderReflectionComObject,
    p_desc: *mut D3dShaderDesc,
) -> i32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let st = &obj.state;
    let creator_ptr = if st.creator.as_bytes().is_empty() {
        ptr::null()
    } else {
        st.creator.as_ptr().cast::<u8>()
    };
    let desc = D3dShaderDesc {
        version: st.version,
        creator: creator_ptr,
        flags: st.flags,
        constant_buffers: st.constant_buffers.len() as u32,
        bound_resources: st.resource_bindings.len() as u32,
        input_parameters: st.input_params.len() as u32,
        output_parameters: st.output_params.len() as u32,
        instruction_count: st.stats.instruction_count,
        temp_register_count: st.stats.temp_register_count,
        temp_array_count: st.stats.temp_array_count,
        def_count: st.stats.def_count,
        dcl_count: st.stats.dcl_count,
        texture_normal_instructions: st.stats.texture_normal_instructions,
        texture_load_instructions: st.stats.texture_load_instructions,
        texture_comp_instructions: st.stats.texture_comp_instructions,
        texture_bias_instructions: st.stats.texture_bias_instructions,
        texture_gradient_instructions: st.stats.texture_gradient_instructions,
        float_instruction_count: st.stats.float_instruction_count,
        int_instruction_count: st.stats.int_instruction_count,
        uint_instruction_count: st.stats.uint_instruction_count,
        static_flow_control_count: st.stats.static_flow_control_count,
        dynamic_flow_control_count: st.stats.dynamic_flow_control_count,
        macro_instruction_count: st.stats.macro_instruction_count,
        array_instruction_count: st.stats.array_instruction_count,
        cut_instruction_count: st.stats.cut_instruction_count,
        emit_instruction_count: st.stats.emit_instruction_count,
        gs_output_topology: st.stats.gs_output_topology,
        gs_max_output_vertex_count: st.stats.gs_max_output_vertex_count,
        input_primitive: st.stats.input_primitive,
        patch_constant_parameters: st.patch_constant_params.len() as u32,
        c_gs_instance_count: st.stats.c_gs_instance_count,
        c_control_points: st.stats.c_control_points,
        hs_output_primitive: st.stats.hs_output_primitive,
        hs_partitioning: st.stats.hs_partitioning,
        tessellator_domain: st.stats.tessellator_domain,
        c_barrier_instructions: st.stats.c_barrier_instructions,
        c_interlocked_instructions: st.stats.c_interlocked_instructions,
        c_texture_store_instructions: st.stats.c_texture_store_instructions,
    };
    // SAFETY: Caller passed a writable `D3dShaderDesc` buffer.
    unsafe { ptr::write_unaligned(p_desc, desc) };
    S_OK
}

unsafe fn reflect_get_cb_by_index_impl(
    this: *mut ShaderReflectionComObject,
    index: u32,
) -> *mut c_void {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return ptr::from_ref(&INVALID_CB_SENTINEL) as *mut c_void;
    };
    if let Some(cb) = obj.cb_objects.get(index as usize) {
        ptr::from_ref(cb) as *mut c_void
    } else {
        ptr::from_ref(&INVALID_CB_SENTINEL) as *mut c_void
    }
}

unsafe fn reflect_get_cb_by_name_impl(
    this: *mut ShaderReflectionComObject,
    name: *const u8,
) -> *mut c_void {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return ptr::from_ref(&INVALID_CB_SENTINEL) as *mut c_void;
    };
    let Some(name_str) = (unsafe { read_cstr_guest(name, 1024) }) else {
        return ptr::from_ref(&INVALID_CB_SENTINEL) as *mut c_void;
    };
    if let Some(idx) = obj
        .state
        .constant_buffers
        .iter()
        .position(|cb| cb.name.to_str().ok() == Some(name_str.as_str()))
    {
        if let Some(cb) = obj.cb_objects.get(idx) {
            return ptr::from_ref(cb) as *mut c_void;
        }
    }
    ptr::from_ref(&INVALID_CB_SENTINEL) as *mut c_void
}

unsafe fn write_resource_binding_desc(
    rb: &ParsedResourceBinding,
    is_d3d12: bool,
    p_desc: *mut c_void,
) {
    if is_d3d12 {
        let desc = D3d12ShaderInputBindDesc {
            name: rb.name.as_ptr().cast::<u8>(),
            input_type: rb.input_type,
            bind_point: rb.bind_point,
            bind_count: rb.bind_count,
            u_flags: rb.flags,
            return_type: rb.return_type,
            dimension: rb.dimension,
            num_samples: rb.num_samples,
            space: rb.space,
            u_id: rb.u_id,
        };
        // SAFETY: Caller verified `p_desc` is writable for `D3d12ShaderInputBindDesc`.
        unsafe { ptr::write_unaligned(p_desc.cast::<D3d12ShaderInputBindDesc>(), desc) };
    } else {
        let desc = D3d11ShaderInputBindDesc {
            name: rb.name.as_ptr().cast::<u8>(),
            input_type: rb.input_type,
            bind_point: rb.bind_point,
            bind_count: rb.bind_count,
            u_flags: rb.flags,
            return_type: rb.return_type,
            dimension: rb.dimension,
            num_samples: rb.num_samples,
        };
        // SAFETY: Caller verified `p_desc` is writable for `D3d11ShaderInputBindDesc`.
        unsafe { ptr::write_unaligned(p_desc.cast::<D3d11ShaderInputBindDesc>(), desc) };
    }
}

unsafe fn reflect_get_resource_binding_desc_impl(
    this: *mut ShaderReflectionComObject,
    resource_index: u32,
    p_desc: *mut c_void,
) -> i32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return E_INVALIDARG;
    };
    let needed = if obj.is_d3d12 {
        size_of::<D3d12ShaderInputBindDesc>()
    } else {
        size_of::<D3d11ShaderInputBindDesc>()
    };
    if !is_valid_guest_void_mut_ptr(p_desc, needed) {
        return E_INVALIDARG;
    }
    let Some(rb) = obj.state.resource_bindings.get(resource_index as usize) else {
        return E_INVALIDARG;
    };
    unsafe { write_resource_binding_desc(rb, obj.is_d3d12, p_desc) };
    S_OK
}

unsafe fn write_sig_param_desc(
    params: &[ParsedSigParam],
    parameter_index: u32,
    p_desc: *mut D3dSignatureParameterDesc,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let Some(param) = params.get(parameter_index as usize) else {
        return E_INVALIDARG;
    };
    let desc = D3dSignatureParameterDesc {
        semantic_name: param.semantic_name.as_ptr().cast::<u8>(),
        semantic_index: param.semantic_index,
        register: param.register,
        system_value_type: param.system_value_type,
        component_type: param.component_type,
        mask: param.mask,
        read_write_mask: param.read_write_mask,
        stream: param.stream,
        min_precision: param.min_precision,
    };
    // SAFETY: Caller verified `p_desc` is writable for `D3dSignatureParameterDesc`.
    unsafe { ptr::write_unaligned(p_desc, desc) };
    S_OK
}

unsafe fn reflect_get_input_param_desc_impl(
    this: *mut ShaderReflectionComObject,
    parameter_index: u32,
    p_desc: *mut D3dSignatureParameterDesc,
) -> i32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return E_INVALIDARG;
    };
    unsafe { write_sig_param_desc(&obj.state.input_params, parameter_index, p_desc) }
}

unsafe fn reflect_get_output_param_desc_impl(
    this: *mut ShaderReflectionComObject,
    parameter_index: u32,
    p_desc: *mut D3dSignatureParameterDesc,
) -> i32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return E_INVALIDARG;
    };
    unsafe { write_sig_param_desc(&obj.state.output_params, parameter_index, p_desc) }
}

unsafe fn reflect_get_patch_constant_param_desc_impl(
    this: *mut ShaderReflectionComObject,
    parameter_index: u32,
    p_desc: *mut D3dSignatureParameterDesc,
) -> i32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return E_INVALIDARG;
    };
    unsafe { write_sig_param_desc(&obj.state.patch_constant_params, parameter_index, p_desc) }
}

unsafe fn reflect_get_variable_by_name_impl(
    _this: *mut ShaderReflectionComObject,
    _name: *const u8,
) -> *mut c_void {
    ptr::from_ref(&INVALID_VAR_SENTINEL) as *mut c_void
}

unsafe fn reflect_get_resource_binding_desc_by_name_impl(
    this: *mut ShaderReflectionComObject,
    name: *const u8,
    p_desc: *mut c_void,
) -> i32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return E_INVALIDARG;
    };
    let needed = if obj.is_d3d12 {
        size_of::<D3d12ShaderInputBindDesc>()
    } else {
        size_of::<D3d11ShaderInputBindDesc>()
    };
    if !is_valid_guest_void_mut_ptr(p_desc, needed) {
        return E_INVALIDARG;
    }
    let Some(name_str) = (unsafe { read_cstr_guest(name, 1024) }) else {
        return E_INVALIDARG;
    };
    let Some(rb) = obj
        .state
        .resource_bindings
        .iter()
        .find(|rb| rb.name.to_str().ok() == Some(name_str.as_str()))
    else {
        return E_INVALIDARG;
    };
    unsafe { write_resource_binding_desc(rb, obj.is_d3d12, p_desc) };
    S_OK
}

unsafe fn reflect_get_mov_count_impl(this: *mut ShaderReflectionComObject) -> u32 {
    unsafe { valid_reflect(this) }.map_or(0, |o| o.state.mov_count)
}

unsafe fn reflect_get_movc_count_impl(this: *mut ShaderReflectionComObject) -> u32 {
    unsafe { valid_reflect(this) }.map_or(0, |o| o.state.movc_count)
}

unsafe fn reflect_get_conversion_count_impl(this: *mut ShaderReflectionComObject) -> u32 {
    unsafe { valid_reflect(this) }.map_or(0, |o| o.state.conversion_count)
}

unsafe fn reflect_get_bitwise_count_impl(this: *mut ShaderReflectionComObject) -> u32 {
    unsafe { valid_reflect(this) }.map_or(0, |o| o.state.bitwise_count)
}

unsafe fn reflect_get_gs_input_primitive_impl(this: *mut ShaderReflectionComObject) -> u32 {
    unsafe { valid_reflect(this) }.map_or(0, |o| o.state.stats.input_primitive)
}

unsafe fn reflect_is_sample_freq_impl(this: *mut ShaderReflectionComObject) -> i32 {
    i32::from(unsafe { valid_reflect(this) }.is_some_and(|o| o.state.is_sample_freq))
}

unsafe fn reflect_get_num_interface_slots_impl(_this: *mut ShaderReflectionComObject) -> u32 {
    0
}

unsafe fn reflect_get_min_feature_level_impl(
    this: *mut ShaderReflectionComObject,
    p_level: *mut u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return E_INVALIDARG;
    };
    if !is_valid_guest_mut_ptr(p_level) {
        return E_INVALIDARG;
    }
    // SAFETY: Caller verified `p_level` is writable.
    unsafe { ptr::write_unaligned(p_level, obj.state.min_feature_level) };
    S_OK
}

unsafe fn reflect_get_thread_group_size_impl(
    this: *mut ShaderReflectionComObject,
    p_x: *mut u32,
    p_y: *mut u32,
    p_z: *mut u32,
) -> u32 {
    let Some(obj) = (unsafe { valid_reflect(this) }) else {
        return 0;
    };
    let [x, y, z] = obj.state.thread_group_size;
    if is_valid_guest_mut_ptr(p_x) {
        // SAFETY: `p_x` checked non-null and above guard page.
        unsafe { ptr::write_unaligned(p_x, x) };
    }
    if is_valid_guest_mut_ptr(p_y) {
        // SAFETY: `p_y` checked non-null and above guard page.
        unsafe { ptr::write_unaligned(p_y, y) };
    }
    if is_valid_guest_mut_ptr(p_z) {
        // SAFETY: `p_z` checked non-null and above guard page.
        unsafe { ptr::write_unaligned(p_z, z) };
    }
    x.saturating_mul(y).saturating_mul(z)
}

unsafe fn reflect_get_requires_flags_impl(this: *mut ShaderReflectionComObject) -> u64 {
    unsafe { valid_reflect(this) }.map_or(0, |o| o.state.requires_flags)
}

// ConstantBuffer, Variable, and Type sub-object methods.

unsafe fn cb_get_desc_impl(
    this: *mut ConstantBufferComObject,
    p_desc: *mut D3dShaderBufferDesc,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let Some(cb) = (unsafe { valid_cb_obj(this) }) else {
        return E_FAIL;
    };
    if !cb.valid {
        return E_FAIL;
    }
    // SAFETY: Caller passed writable `D3dShaderBufferDesc`.
    unsafe { ptr::write_unaligned(p_desc, cb.desc) };
    S_OK
}

unsafe fn cb_get_var_by_index_impl(
    _this: *mut ConstantBufferComObject,
    _index: u32,
) -> *mut c_void {
    ptr::from_ref(&INVALID_VAR_SENTINEL) as *mut c_void
}

unsafe fn cb_get_var_by_name_impl(
    _this: *mut ConstantBufferComObject,
    _name: *const u8,
) -> *mut c_void {
    ptr::from_ref(&INVALID_VAR_SENTINEL) as *mut c_void
}

unsafe fn sentinel_var_get_desc_impl(
    _this: *mut SentinelVariableComObject,
    _p_desc: *mut c_void,
) -> i32 {
    E_FAIL
}

unsafe fn sentinel_var_get_type_impl(_this: *mut SentinelVariableComObject) -> *mut c_void {
    ptr::from_ref(&INVALID_TYPE_SENTINEL) as *mut c_void
}

unsafe fn sentinel_var_get_buffer_impl(_this: *mut SentinelVariableComObject) -> *mut c_void {
    ptr::from_ref(&INVALID_CB_SENTINEL) as *mut c_void
}

unsafe fn sentinel_var_get_iface_slot_impl(
    _this: *mut SentinelVariableComObject,
    _array_index: u32,
) -> u32 {
    u32::MAX
}

unsafe fn sentinel_type_get_desc_impl(
    _this: *mut SentinelTypeComObject,
    _p_desc: *mut c_void,
) -> i32 {
    E_FAIL
}

unsafe fn sentinel_type_get_member_by_index_impl(
    _this: *mut SentinelTypeComObject,
    _idx: u32,
) -> *mut c_void {
    ptr::from_ref(&INVALID_TYPE_SENTINEL) as *mut c_void
}

unsafe fn sentinel_type_get_member_by_name_impl(
    _this: *mut SentinelTypeComObject,
    _name: *const u8,
) -> *mut c_void {
    ptr::from_ref(&INVALID_TYPE_SENTINEL) as *mut c_void
}

unsafe fn sentinel_type_get_member_name_impl(
    _this: *mut SentinelTypeComObject,
    _idx: u32,
) -> *const u8 {
    ptr::null()
}

unsafe fn sentinel_type_is_equal_impl(
    _this: *mut SentinelTypeComObject,
    _p_type: *mut c_void,
) -> i32 {
    E_FAIL
}

unsafe fn sentinel_type_get_sub_type_impl(_this: *mut SentinelTypeComObject) -> *mut c_void {
    ptr::from_ref(&INVALID_TYPE_SENTINEL) as *mut c_void
}

unsafe fn sentinel_type_get_num_ifaces_impl(_this: *mut SentinelTypeComObject) -> u32 {
    0
}

d3dc_com_fn!(reflect_qi(this: *mut ShaderReflectionComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => reflect_qi_impl);
d3dc_com_fn!(reflect_add_ref(this: *mut ShaderReflectionComObject) -> u32 => reflect_add_ref_impl);
d3dc_com_fn!(reflect_release(this: *mut ShaderReflectionComObject) -> u32 => reflect_release_impl);
d3dc_com_fn!(reflect_get_desc(this: *mut ShaderReflectionComObject, p_desc: *mut D3dShaderDesc) -> i32 => reflect_get_desc_impl);
d3dc_com_fn!(reflect_get_cb_by_index(this: *mut ShaderReflectionComObject, index: u32) -> *mut c_void => reflect_get_cb_by_index_impl);
d3dc_com_fn!(reflect_get_cb_by_name(this: *mut ShaderReflectionComObject, name: *const u8) -> *mut c_void => reflect_get_cb_by_name_impl);
d3dc_com_fn!(reflect_get_rb_desc(this: *mut ShaderReflectionComObject, idx: u32, p_desc: *mut c_void) -> i32 => reflect_get_resource_binding_desc_impl);
d3dc_com_fn!(reflect_get_in_param(this: *mut ShaderReflectionComObject, idx: u32, p_desc: *mut D3dSignatureParameterDesc) -> i32 => reflect_get_input_param_desc_impl);
d3dc_com_fn!(reflect_get_out_param(this: *mut ShaderReflectionComObject, idx: u32, p_desc: *mut D3dSignatureParameterDesc) -> i32 => reflect_get_output_param_desc_impl);
d3dc_com_fn!(reflect_get_patch_param(this: *mut ShaderReflectionComObject, idx: u32, p_desc: *mut D3dSignatureParameterDesc) -> i32 => reflect_get_patch_constant_param_desc_impl);
d3dc_com_fn!(reflect_get_var_by_name(this: *mut ShaderReflectionComObject, name: *const u8) -> *mut c_void => reflect_get_variable_by_name_impl);
d3dc_com_fn!(reflect_get_rb_by_name(this: *mut ShaderReflectionComObject, name: *const u8, p_desc: *mut c_void) -> i32 => reflect_get_resource_binding_desc_by_name_impl);
d3dc_com_fn!(reflect_get_mov_cnt(this: *mut ShaderReflectionComObject) -> u32 => reflect_get_mov_count_impl);
d3dc_com_fn!(reflect_get_movc_cnt(this: *mut ShaderReflectionComObject) -> u32 => reflect_get_movc_count_impl);
d3dc_com_fn!(reflect_get_conv_cnt(this: *mut ShaderReflectionComObject) -> u32 => reflect_get_conversion_count_impl);
d3dc_com_fn!(reflect_get_bit_cnt(this: *mut ShaderReflectionComObject) -> u32 => reflect_get_bitwise_count_impl);
d3dc_com_fn!(reflect_get_gs_prim(this: *mut ShaderReflectionComObject) -> u32 => reflect_get_gs_input_primitive_impl);
d3dc_com_fn!(reflect_is_sample_freq(this: *mut ShaderReflectionComObject) -> i32 => reflect_is_sample_freq_impl);
d3dc_com_fn!(reflect_get_num_iface(this: *mut ShaderReflectionComObject) -> u32 => reflect_get_num_interface_slots_impl);
d3dc_com_fn!(reflect_get_min_fl(this: *mut ShaderReflectionComObject, p_level: *mut u32) -> i32 => reflect_get_min_feature_level_impl);
d3dc_com_fn!(reflect_get_tg_size(this: *mut ShaderReflectionComObject, px: *mut u32, py: *mut u32, pz: *mut u32) -> u32 => reflect_get_thread_group_size_impl);
d3dc_com_fn!(reflect_get_req_flags(this: *mut ShaderReflectionComObject) -> u64 => reflect_get_requires_flags_impl);

d3dc_com_fn!(cb_get_desc(this: *mut ConstantBufferComObject, p_desc: *mut D3dShaderBufferDesc) -> i32 => cb_get_desc_impl);
d3dc_com_fn!(cb_get_var_by_index(this: *mut ConstantBufferComObject, index: u32) -> *mut c_void => cb_get_var_by_index_impl);
d3dc_com_fn!(cb_get_var_by_name(this: *mut ConstantBufferComObject, name: *const u8) -> *mut c_void => cb_get_var_by_name_impl);

d3dc_com_fn!(sentinel_var_get_desc(this: *mut SentinelVariableComObject, p_desc: *mut c_void) -> i32 => sentinel_var_get_desc_impl);
d3dc_com_fn!(sentinel_var_get_type(this: *mut SentinelVariableComObject) -> *mut c_void => sentinel_var_get_type_impl);
d3dc_com_fn!(sentinel_var_get_buffer(this: *mut SentinelVariableComObject) -> *mut c_void => sentinel_var_get_buffer_impl);
d3dc_com_fn!(sentinel_var_get_iface_slot(this: *mut SentinelVariableComObject, idx: u32) -> u32 => sentinel_var_get_iface_slot_impl);

d3dc_com_fn!(sentinel_type_get_desc(this: *mut SentinelTypeComObject, p_desc: *mut c_void) -> i32 => sentinel_type_get_desc_impl);
d3dc_com_fn!(sentinel_type_get_member_by_index(this: *mut SentinelTypeComObject, idx: u32) -> *mut c_void => sentinel_type_get_member_by_index_impl);
d3dc_com_fn!(sentinel_type_get_member_by_name(this: *mut SentinelTypeComObject, name: *const u8) -> *mut c_void => sentinel_type_get_member_by_name_impl);
d3dc_com_fn!(sentinel_type_get_member_name(this: *mut SentinelTypeComObject, idx: u32) -> *const u8 => sentinel_type_get_member_name_impl);
d3dc_com_fn!(sentinel_type_is_equal(this: *mut SentinelTypeComObject, p_type: *mut c_void) -> i32 => sentinel_type_is_equal_impl);
d3dc_com_fn!(sentinel_type_get_sub_type(this: *mut SentinelTypeComObject) -> *mut c_void => sentinel_type_get_sub_type_impl);
d3dc_com_fn!(sentinel_type_get_num_ifaces(this: *mut SentinelTypeComObject) -> u32 => sentinel_type_get_num_ifaces_impl);

const REFLECTION_VTBL_ENTRIES: [*const c_void; 22] = [
    reflect_qi as *const c_void,
    reflect_add_ref as *const c_void,
    reflect_release as *const c_void,
    reflect_get_desc as *const c_void,
    reflect_get_cb_by_index as *const c_void,
    reflect_get_cb_by_name as *const c_void,
    reflect_get_rb_desc as *const c_void,
    reflect_get_in_param as *const c_void,
    reflect_get_out_param as *const c_void,
    reflect_get_patch_param as *const c_void,
    reflect_get_var_by_name as *const c_void,
    reflect_get_rb_by_name as *const c_void,
    reflect_get_mov_cnt as *const c_void,
    reflect_get_movc_cnt as *const c_void,
    reflect_get_conv_cnt as *const c_void,
    reflect_get_bit_cnt as *const c_void,
    reflect_get_gs_prim as *const c_void,
    reflect_is_sample_freq as *const c_void,
    reflect_get_num_iface as *const c_void,
    reflect_get_min_fl as *const c_void,
    reflect_get_tg_size as *const c_void,
    reflect_get_req_flags as *const c_void,
];

static VTBL_ID3D12_SHADER_REFLECTION: SyncVtbl<22> = SyncVtbl(REFLECTION_VTBL_ENTRIES);
static VTBL_ID3D11_SHADER_REFLECTION: SyncVtbl<22> = SyncVtbl(REFLECTION_VTBL_ENTRIES);

static VTBL_SHADER_REFLECTION_CB: SyncVtbl<3> = SyncVtbl([
    cb_get_desc as *const c_void,
    cb_get_var_by_index as *const c_void,
    cb_get_var_by_name as *const c_void,
]);

static VTBL_SHADER_REFLECTION_VAR: SyncVtbl<4> = SyncVtbl([
    sentinel_var_get_desc as *const c_void,
    sentinel_var_get_type as *const c_void,
    sentinel_var_get_buffer as *const c_void,
    sentinel_var_get_iface_slot as *const c_void,
]);

static VTBL_SHADER_REFLECTION_TYPE: SyncVtbl<11> = SyncVtbl([
    sentinel_type_get_desc as *const c_void,
    sentinel_type_get_member_by_index as *const c_void,
    sentinel_type_get_member_by_name as *const c_void,
    sentinel_type_get_member_name as *const c_void,
    sentinel_type_is_equal as *const c_void,
    sentinel_type_get_sub_type as *const c_void,
    sentinel_type_get_sub_type as *const c_void,
    sentinel_type_get_num_ifaces as *const c_void,
    sentinel_type_get_member_by_index as *const c_void,
    sentinel_type_is_equal as *const c_void,
    sentinel_type_is_equal as *const c_void,
]);

// ---- Public Win64 ABI `d3dcompiler_47.dll` Exports ----

unsafe fn read_guest_dxbc_slice<'a>(ptr: *const c_void, size: usize) -> Result<&'a [u8], i32> {
    if size == 0 || size > D3DCOMPILER_MAX_BLOB_BYTES || !is_valid_guest_void_ptr(ptr, size) {
        return Err(E_INVALIDARG);
    }
    // SAFETY: Caller supplies a valid guest byte slice of `size` bytes within canonical range.
    Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), size) })
}

d3dc_pub_abi_fn!(
    /// Win64 ABI `d3dcompiler_47.dll!D3DCreateBlob`: allocates a zero-initialized,
    /// refcounted `ID3DBlob` capped at 64 MiB.
    ///
    /// # Safety
    /// `pp_blob` must be a valid writable pointer (returns `E_INVALIDARG` if invalid).
    #[allow(non_snake_case)]
    pub D3DCreateBlob(size: usize, pp_blob: *mut *mut D3dBlobComObject) -> i32 {
        if !is_valid_guest_mut_ptr(pp_blob) {
            return E_INVALIDARG;
        }
        // SAFETY: `pp_blob` was verified writable above.
        unsafe { ptr::write_unaligned(pp_blob, ptr::null_mut()) };
        let obj = match D3dBlobComObject::allocate(size) {
            Ok(p) => p,
            Err(hr) => return hr,
        };
        // SAFETY: `pp_blob` is writable.
        unsafe { ptr::write_unaligned(pp_blob, obj) };
        S_OK
    }
);

d3dc_pub_abi_fn!(
    /// Win64 ABI `d3dcompiler_47.dll!D3DGetBlobPart`: extracts a specific part from a DXBC
    /// container into a newly allocated `ID3DBlob`.
    ///
    /// # Safety
    /// `p_src_data` must point to `src_data_size` readable bytes and `pp_part` must be writable.
    #[allow(non_snake_case)]
    pub D3DGetBlobPart(
        p_src_data: *const c_void,
        src_data_size: usize,
        part: u32,
        flags: u32,
        pp_part: *mut *mut D3dBlobComObject,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(pp_part) {
            return E_INVALIDARG;
        }
        // SAFETY: `pp_part` was verified writable above.
        unsafe { ptr::write_unaligned(pp_part, ptr::null_mut()) };
        let src = match unsafe { read_guest_dxbc_slice(p_src_data, src_data_size) } {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let extracted = match get_dxbc_blob_part_bytes(src, part, flags) {
            Ok(bytes) => bytes,
            Err(hr) => return hr,
        };
        let blob = match D3dBlobComObject::from_bytes(&extracted) {
            Ok(b) => b,
            Err(hr) => return hr,
        };
        // SAFETY: `pp_part` is writable.
        unsafe { ptr::write_unaligned(pp_part, blob) };
        S_OK
    }
);

d3dc_pub_abi_fn!(
    /// Win64 ABI `d3dcompiler_47.dll!D3DGetInputSignatureBlob`.
    ///
    /// # Safety
    /// `p_src_data` must point to `src_data_size` readable bytes and `pp_signature_blob` must be writable.
    #[allow(non_snake_case)]
    pub D3DGetInputSignatureBlob(
        p_src_data: *const c_void,
        src_data_size: usize,
        pp_signature_blob: *mut *mut D3dBlobComObject,
    ) -> i32 {
        unsafe {
            D3DGetBlobPart(
                p_src_data,
                src_data_size,
                D3D_BLOB_INPUT_SIGNATURE_BLOB,
                0,
                pp_signature_blob,
            )
        }
    }
);

d3dc_pub_abi_fn!(
    /// Win64 ABI `d3dcompiler_47.dll!D3DGetOutputSignatureBlob`.
    ///
    /// # Safety
    /// `p_src_data` must point to `src_data_size` readable bytes and `pp_signature_blob` must be writable.
    #[allow(non_snake_case)]
    pub D3DGetOutputSignatureBlob(
        p_src_data: *const c_void,
        src_data_size: usize,
        pp_signature_blob: *mut *mut D3dBlobComObject,
    ) -> i32 {
        unsafe {
            D3DGetBlobPart(
                p_src_data,
                src_data_size,
                D3D_BLOB_OUTPUT_SIGNATURE_BLOB,
                0,
                pp_signature_blob,
            )
        }
    }
);

d3dc_pub_abi_fn!(
    /// Win64 ABI `d3dcompiler_47.dll!D3DGetInputAndOutputSignatureBlob`.
    ///
    /// # Safety
    /// `p_src_data` must point to `src_data_size` readable bytes and `pp_signature_blob` must be writable.
    #[allow(non_snake_case)]
    pub D3DGetInputAndOutputSignatureBlob(
        p_src_data: *const c_void,
        src_data_size: usize,
        pp_signature_blob: *mut *mut D3dBlobComObject,
    ) -> i32 {
        unsafe {
            D3DGetBlobPart(
                p_src_data,
                src_data_size,
                D3D_BLOB_INPUT_AND_OUTPUT_SIGNATURE_BLOB,
                0,
                pp_signature_blob,
            )
        }
    }
);

d3dc_pub_abi_fn!(
    /// Win64 ABI `d3dcompiler_47.dll!D3DStripShader`: strips requested debug, reflection,
    /// test, private-data, or root-signature chunks and rebuilds a valid DXBC container.
    ///
    /// # Safety
    /// `p_shader_bytecode` must point to `bytecode_length` readable bytes and `pp_stripped_blob` must be writable.
    #[allow(non_snake_case)]
    pub D3DStripShader(
        p_shader_bytecode: *const c_void,
        bytecode_length: usize,
        u_strip_flags: u32,
        pp_stripped_blob: *mut *mut D3dBlobComObject,
    ) -> i32 {
        if !is_valid_guest_mut_ptr(pp_stripped_blob) {
            return E_INVALIDARG;
        }
        // SAFETY: `pp_stripped_blob` was verified writable above.
        unsafe { ptr::write_unaligned(pp_stripped_blob, ptr::null_mut()) };
        let src = match unsafe { read_guest_dxbc_slice(p_shader_bytecode, bytecode_length) } {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let stripped = match strip_dxbc_shader_bytes(src, u_strip_flags) {
            Ok(bytes) => bytes,
            Err(hr) => return hr,
        };
        let blob = match D3dBlobComObject::from_bytes(&stripped) {
            Ok(b) => b,
            Err(hr) => return hr,
        };
        // SAFETY: `pp_stripped_blob` is writable.
        unsafe { ptr::write_unaligned(pp_stripped_blob, blob) };
        S_OK
    }
);

d3dc_pub_abi_fn!(
    /// Win64 ABI `d3dcompiler_47.dll!D3DReflect`: parses a DXBC container into a refcounted
    /// `ID3D12ShaderReflection` or `ID3D11ShaderReflection` COM object.
    ///
    /// # Safety
    /// `p_src_data`, `p_interface`, and `pp_reflector` must satisfy Win64 COM pointer contracts.
    #[allow(non_snake_case)]
    pub D3DReflect(
        p_src_data: *const c_void,
        src_data_size: usize,
        p_interface: *const Guid,
        pp_reflector: *mut *mut c_void,
    ) -> i32 {
        if unsafe { init_out_ptr(pp_reflector) }.is_err() {
            return E_POINTER;
        }
        let Some(iid) = (unsafe { read_guid_safe(p_interface) }) else {
            return E_INVALIDARG;
        };
        let is_d3d12 = if iid == IID_ID3D12_SHADER_REFLECTION || iid == IID_IUNKNOWN {
            true
        } else if iid == IID_ID3D11_SHADER_REFLECTION {
            false
        } else {
            return E_NOINTERFACE;
        };
        let src = match unsafe { read_guest_dxbc_slice(p_src_data, src_data_size) } {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let parsed = match parse_dxbc_reflection(src) {
            Ok(r) => r,
            Err(hr) => return hr,
        };
        let obj = ShaderReflectionComObject::new(parsed, is_d3d12);
        // SAFETY: `pp_reflector` was verified writable by `init_out_ptr`.
        unsafe { ptr::write_unaligned(pp_reflector, obj.cast::<c_void>()) };
        S_OK
    }
);

/// Resolves standalone `d3dcompiler_47.dll` export addresses implemented by this module.
#[must_use]
pub fn lookup_d3dcompiler_com_export(sym_name: &str) -> Option<u64> {
    let addr: usize = match sym_name {
        "D3DCreateBlob" => D3DCreateBlob as *const () as usize,
        "D3DGetBlobPart" => D3DGetBlobPart as *const () as usize,
        "D3DGetInputSignatureBlob" => D3DGetInputSignatureBlob as *const () as usize,
        "D3DGetOutputSignatureBlob" => D3DGetOutputSignatureBlob as *const () as usize,
        "D3DGetInputAndOutputSignatureBlob" => {
            D3DGetInputAndOutputSignatureBlob as *const () as usize
        }
        "D3DStripShader" => D3DStripShader as *const () as usize,
        "D3DReflect" => D3DReflect as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_shader::{
        compile_hlsl_to_dxbc, encode_dxbc_rdef_chunk, encode_dxbc_signature_chunk,
        DxbcConstantBufferDesc, DxbcResourceBindingDesc, HlslCompileOptions,
    };
    use std::ffi::CStr;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    unsafe fn vslot<T: Copy>(obj: *mut c_void, index: usize) -> T {
        let vtbl = *(obj as *const *const *const c_void);
        let p = *vtbl.add(index);
        std::mem::transmute_copy(&p)
    }

    type FnQi = abi_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32);
    type FnAddRef = abi_fn!(fn(*mut c_void) -> u32);
    type FnRelease = abi_fn!(fn(*mut c_void) -> u32);
    type FnBlobPtr = abi_fn!(fn(*mut c_void) -> *mut c_void);
    type FnBlobSize = abi_fn!(fn(*mut c_void) -> usize);

    type FnGetShaderDesc = abi_fn!(fn(*mut c_void, *mut D3dShaderDesc) -> i32);
    type FnGetCbByIdx = abi_fn!(fn(*mut c_void, u32) -> *mut c_void);
    type FnGetCbByName = abi_fn!(fn(*mut c_void, *const u8) -> *mut c_void);
    type FnGetRbDesc = abi_fn!(fn(*mut c_void, u32, *mut c_void) -> i32);
    type FnGetSigDesc = abi_fn!(fn(*mut c_void, u32, *mut D3dSignatureParameterDesc) -> i32);
    type FnGetRbByName = abi_fn!(fn(*mut c_void, *const u8, *mut c_void) -> i32);
    type FnGetU32 = abi_fn!(fn(*mut c_void) -> u32);
    type FnGetMinFl = abi_fn!(fn(*mut c_void, *mut u32) -> i32);
    type FnGetTgSize = abi_fn!(fn(*mut c_void, *mut u32, *mut u32, *mut u32) -> u32);
    type FnCbGetDesc = abi_fn!(fn(*mut c_void, *mut D3dShaderBufferDesc) -> i32);

    fn build_stat_payload_148(
        instruction_count: u32,
        temp_reg_count: u32,
        dcl_count: u32,
        float_count: u32,
        barrier_count: u32,
    ) -> Vec<u8> {
        let mut words = [0u32; 37];
        words[0] = instruction_count;
        words[1] = temp_reg_count;
        words[4] = dcl_count;
        words[10] = float_count;
        words[27] = barrier_count;
        let mut out = Vec::with_capacity(148);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn build_sample_dxbc_with_all_chunks() -> Vec<u8> {
        let isgn = encode_dxbc_signature_chunk(&[
            ("POSITION", 0, 0, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x03),
        ]);
        let osgn = encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("COLOR", 0, 0, 3, 1, 0x0F),
        ]);
        let cbs = [DxbcConstantBufferDesc {
            name: "PerFrameCB".to_owned(),
            buffer_type: 0,
            variables: 2,
            size_bytes: 128,
            flags: 1,
        }];
        let rbs = [
            DxbcResourceBindingDesc {
                name: "PerFrameCB".to_owned(),
                shader_input_type: 0,
                return_type: 0,
                dimension: 0,
                num_samples: 0,
                bind_point: 0,
                bind_count: 1,
                flags: 0,
            },
            DxbcResourceBindingDesc {
                name: "g_AlbedoTex".to_owned(),
                shader_input_type: 2,
                return_type: 5,
                dimension: 4,
                num_samples: 0,
                bind_point: 3,
                bind_count: 1,
                flags: 0,
            },
        ];
        // program_type = 1 (Vertex Shader), SM 5.0
        let rdef = encode_dxbc_rdef_chunk(&cbs, &rbs, 1, "AnotherLayer Test FXC 5.0");
        let stat = build_stat_payload_148(42, 4, 3, 30, 0);
        // Minimal valid SM5 VS (`vs_5_0`, len=4: version, len, mov, ret)
        let shex_words: [u32; 4] = [0x0001_0050, 4, (1 << 24) | 0x36, (1 << 24) | 0x3E];
        let mut shex = Vec::with_capacity(16);
        for w in shex_words {
            shex.extend_from_slice(&w.to_le_bytes());
        }
        let sdbg = b"DEBUG_LINES_DATA";
        let priv_data = b"CUSTOM_PRIV_PAYLOAD";
        let rts0 = b"FAKE_RTS0_DATA_BYTES_012";
        let talt = b"TEST_BLOB";

        build_dxbc_container_md5(
            1,
            0,
            &[
                (b"RDEF", &rdef),
                (b"STAT", &stat),
                (b"ISGN", &isgn),
                (b"OSGN", &osgn),
                (b"SHEX", &shex),
                (b"SDBG", sdbg),
                (b"PRIV", priv_data),
                (b"RTS0", rts0),
                (b"TALT", talt),
            ],
        )
        .expect("build sample dxbc")
    }

    #[test]
    fn md5_rfc1321_vectors_and_dxbc_md5_verify() {
        let hex = |bytes: [u8; 16]| -> String {
            bytes.iter().fold(String::new(), |mut acc, b| {
                use std::fmt::Write as _;
                let _ = write!(acc, "{b:02x}");
                acc
            })
        };
        assert_eq!(hex(md5_rfc1321(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(md5_rfc1321(b"a")), "0cc175b9c0f1b6a831c399e269772661");
        assert_eq!(hex(md5_rfc1321(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            hex(md5_rfc1321(b"message digest")),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        assert_eq!(
            hex(md5_rfc1321(b"abcdefghijklmnopqrstuvwxyz")),
            "c3fcd3d76192e4007dfb496cca67e13b"
        );

        let dxbc = build_sample_dxbc_with_all_chunks();
        assert!(verify_dxbc_md5(&dxbc));
        // Also test >= 56 byte tail branch (`body_after_digest.len() % 64 >= 56`).
        // 12 (version+size+count) + 4 (1 offset) + 8 (chunk hdr) + 33 = 57 bytes.
        let payload_33 = [0xABu8; 33];
        let edge_dxbc = build_dxbc_container_md5(1, 0, &[(b"PRIV", &payload_33)]).unwrap();
        assert_eq!((edge_dxbc.len() - 20) % 64, 57);
        assert!(verify_dxbc_md5(&edge_dxbc));

        // Corrupting 1 byte invalidates DXBC MD5 checksum.
        let mut corrupted = dxbc;
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x01;
        assert!(!verify_dxbc_md5(&corrupted));
    }

    #[test]
    fn d3d_create_blob_lifecycle_zero_init_bounds_and_qi() {
        unsafe {
            assert!(lookup_d3dcompiler_com_export("D3DCreateBlob").is_some());
            assert!(lookup_d3dcompiler_com_export("D3DReflect").is_some());
            assert!(lookup_d3dcompiler_com_export("NonExistent").is_none());

            // Null out pointer and oversize (> 64 MiB) fail cleanly.
            assert_eq!(D3DCreateBlob(64, ptr::null_mut()), E_INVALIDARG);
            let mut blob: *mut D3dBlobComObject = 0x1234usize as *mut D3dBlobComObject;
            assert_eq!(
                D3DCreateBlob(D3DCOMPILER_MAX_BLOB_BYTES + 1, &mut blob),
                E_OUTOFMEMORY
            );
            assert!(blob.is_null());

            // Zero-byte blob returns valid non-null pointer and size 0.
            assert_eq!(D3DCreateBlob(0, &mut blob), S_OK);
            assert!(!blob.is_null());
            let ptr_fn: FnBlobPtr = vslot(blob.cast(), 3);
            let sz_fn: FnBlobSize = vslot(blob.cast(), 4);
            let rel_fn: FnRelease = vslot(blob.cast(), 2);
            assert!(!ptr_fn(blob.cast()).is_null());
            assert_eq!(sz_fn(blob.cast()), 0);
            assert_eq!(rel_fn(blob.cast()), 0);

            // Standard 256-byte blob: zero-initialized, QI/AddRef/Release lifecycle.
            assert_eq!(D3DCreateBlob(256, &mut blob), S_OK);
            assert_eq!((*blob).current_ref_count(), 1);
            let qi: FnQi = vslot(blob.cast(), 0);
            let add_ref: FnAddRef = vslot(blob.cast(), 1);
            let release: FnRelease = vslot(blob.cast(), 2);
            let get_ptr: FnBlobPtr = vslot(blob.cast(), 3);
            let get_sz: FnBlobSize = vslot(blob.cast(), 4);

            assert_eq!(get_sz(blob.cast()), 256);
            let buf_ptr = get_ptr(blob.cast()).cast::<u8>();
            assert!(!buf_ptr.is_null());
            let slice = std::slice::from_raw_parts(buf_ptr, 256);
            assert!(slice.iter().all(|&b| b == 0));

            let mut unk_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(qi(blob.cast(), &IID_IUNKNOWN, &mut unk_ptr), S_OK);
            assert_eq!(unk_ptr, blob.cast());
            let mut blob_ptr2: *mut c_void = ptr::null_mut();
            assert_eq!(qi(blob.cast(), &IID_ID3DBLOB, &mut blob_ptr2), S_OK);
            assert_eq!(add_ref(blob.cast()), 4);
            let mut bad_ptr: *mut c_void = 0xDEADusize as *mut c_void;
            assert_eq!(
                qi(blob.cast(), &IID_ID3D12_SHADER_REFLECTION, &mut bad_ptr),
                E_NOINTERFACE
            );
            assert!(bad_ptr.is_null());
            assert_eq!(qi(blob.cast(), &IID_ID3DBLOB, ptr::null_mut()), E_POINTER);

            assert_eq!(release(blob.cast()), 3);
            assert_eq!(release(blob_ptr2), 2);
            assert_eq!(release(unk_ptr), 1);
            assert_eq!(release(blob.cast()), 0);
        }
    }

    #[test]
    fn dxbc_parser_rejects_truncated_and_malformed_containers_without_panics() {
        assert_eq!(parse_dxbc_view(&[]), Err(E_INVALIDARG));
        assert_eq!(parse_dxbc_view(&[0u8; 31]), Err(E_INVALIDARG));

        let mut bad_magic = build_sample_dxbc_with_all_chunks();
        bad_magic[0] = b'X';
        assert_eq!(parse_dxbc_view(&bad_magic), Err(E_INVALIDARG));

        // Truncated below declared total_size.
        let valid = build_sample_dxbc_with_all_chunks();
        assert_eq!(
            parse_dxbc_view(&valid[..valid.len() - 4]),
            Err(E_INVALIDARG)
        );

        // Total size smaller than 32-byte header.
        let mut small_total = valid.clone();
        small_total[24..28].copy_from_slice(&16u32.to_le_bytes());
        assert_eq!(parse_dxbc_view(&small_total), Err(E_INVALIDARG));

        // Huge chunk count overflowing table bounds.
        let mut huge_chunks = valid.clone();
        huge_chunks[28..32].copy_from_slice(&0x1000_0000u32.to_le_bytes());
        assert_eq!(parse_dxbc_view(&huge_chunks), Err(E_INVALIDARG));

        // Chunk offset pointing inside the 32-byte header + offset table.
        let mut overlap_hdr = valid.clone();
        overlap_hdr[32..36].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(parse_dxbc_view(&overlap_hdr), Err(E_INVALIDARG));

        // Chunk payload size overflowing total_size.
        let mut oob_chunk = valid;
        let first_off = u32::from_le_bytes(oob_chunk[32..36].try_into().unwrap()) as usize;
        oob_chunk[first_off + 4..first_off + 8].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        assert_eq!(parse_dxbc_view(&oob_chunk), Err(E_INVALIDARG));
    }

    #[test]
    fn d3d_get_blob_part_and_signature_helpers_extract_all_parts() {
        let dxbc = build_sample_dxbc_with_all_chunks();
        unsafe {
            let mut part_blob: *mut D3dBlobComObject = ptr::null_mut();

            // Input signature helper wraps valid DXBC with ISGN.
            assert_eq!(
                D3DGetInputSignatureBlob(dxbc.as_ptr().cast(), dxbc.len(), &mut part_blob),
                S_OK
            );
            let in_view = parse_dxbc_view((*part_blob).as_slice()).expect("valid input sig DXBC");
            assert!(verify_dxbc_md5((*part_blob).as_slice()));
            assert_eq!(in_view.chunks.len(), 1);
            assert_eq!(&in_view.chunks[0].fourcc, b"ISGN");
            assert_eq!(blob_release_impl(part_blob), 0);

            // Output signature helper wraps valid DXBC with OSGN.
            assert_eq!(
                D3DGetOutputSignatureBlob(dxbc.as_ptr().cast(), dxbc.len(), &mut part_blob),
                S_OK
            );
            let out_view = parse_dxbc_view((*part_blob).as_slice()).expect("valid output sig DXBC");
            assert_eq!(out_view.chunks.len(), 1);
            assert_eq!(&out_view.chunks[0].fourcc, b"OSGN");
            assert_eq!(blob_release_impl(part_blob), 0);

            // Combined input + output signature helper wraps both chunks.
            assert_eq!(
                D3DGetInputAndOutputSignatureBlob(dxbc.as_ptr().cast(), dxbc.len(), &mut part_blob),
                S_OK
            );
            let io_view = parse_dxbc_view((*part_blob).as_slice()).expect("valid IO sig DXBC");
            assert!(verify_dxbc_md5((*part_blob).as_slice()));
            assert_eq!(io_view.chunks.len(), 2);
            assert_eq!(&io_view.chunks[0].fourcc, b"ISGN");
            assert_eq!(&io_view.chunks[1].fourcc, b"OSGN");
            assert_eq!(blob_release_impl(part_blob), 0);

            // Root signature, private data, and debug info parts.
            assert_eq!(
                D3DGetBlobPart(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    D3D_BLOB_ROOT_SIGNATURE,
                    0,
                    &mut part_blob
                ),
                S_OK
            );
            let rts_view = parse_dxbc_view((*part_blob).as_slice()).expect("valid RTS0 DXBC");
            assert_eq!(rts_view.chunks[0].payload, b"FAKE_RTS0_DATA_BYTES_012");
            assert_eq!(blob_release_impl(part_blob), 0);

            assert_eq!(
                D3DGetBlobPart(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    D3D_BLOB_PRIVATE_DATA,
                    0,
                    &mut part_blob
                ),
                S_OK
            );
            assert_eq!((*part_blob).as_slice(), b"CUSTOM_PRIV_PAYLOAD");
            assert_eq!(blob_release_impl(part_blob), 0);

            assert_eq!(
                D3DGetBlobPart(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    D3D_BLOB_DEBUG_INFO,
                    0,
                    &mut part_blob
                ),
                S_OK
            );
            assert_eq!((*part_blob).as_slice(), b"DEBUG_LINES_DATA");
            assert_eq!(blob_release_impl(part_blob), 0);

            // Missing part returns E_FAIL, non-zero flags or invalid part returns E_INVALIDARG.
            assert_eq!(
                D3DGetBlobPart(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    D3D_BLOB_PATCH_CONSTANT_SIGNATURE_BLOB,
                    0,
                    &mut part_blob
                ),
                E_FAIL
            );
            assert!(part_blob.is_null());
            assert_eq!(
                D3DGetBlobPart(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    D3D_BLOB_INPUT_SIGNATURE_BLOB,
                    1,
                    &mut part_blob
                ),
                E_INVALIDARG
            );
            assert_eq!(
                D3DGetBlobPart(dxbc.as_ptr().cast(), dxbc.len(), 0xFFFF, 0, &mut part_blob),
                E_INVALIDARG
            );
        }
    }

    #[test]
    fn d3d_strip_shader_rebuilds_valid_dxbc_with_md5_and_round_trips() {
        let dxbc = build_sample_dxbc_with_all_chunks();
        unsafe {
            let mut stripped_blob: *mut D3dBlobComObject = ptr::null_mut();
            let flags = D3DCOMPILER_STRIP_REFLECTION_DATA
                | D3DCOMPILER_STRIP_DEBUG_INFO
                | D3DCOMPILER_STRIP_TEST_BLOBS
                | D3DCOMPILER_STRIP_PRIVATE_DATA
                | D3DCOMPILER_STRIP_ROOT_SIGNATURE;
            assert_eq!(
                D3DStripShader(dxbc.as_ptr().cast(), dxbc.len(), flags, &mut stripped_blob),
                S_OK
            );
            assert!(!stripped_blob.is_null());
            let stripped_bytes = (*stripped_blob).as_slice();
            assert!(stripped_bytes.len() < dxbc.len());
            assert!(verify_dxbc_md5(stripped_bytes));

            let view = parse_dxbc_view(stripped_bytes).expect("stripped container must parse");
            let fourccs: Vec<[u8; 4]> = view.chunks.iter().map(|c| c.fourcc).collect();
            assert_eq!(fourccs, vec![*b"ISGN", *b"OSGN", *b"SHEX"]);

            // Round-trip: reflection still works on stripped container (using ISGN/OSGN/SHEX).
            let mut reflector: *mut c_void = ptr::null_mut();
            assert_eq!(
                D3DReflect(
                    stripped_bytes.as_ptr().cast(),
                    stripped_bytes.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut reflector
                ),
                S_OK
            );
            let get_desc: FnGetShaderDesc = vslot(reflector, 3);
            let mut desc = std::mem::zeroed::<D3dShaderDesc>();
            assert_eq!(get_desc(reflector, &mut desc), S_OK);
            assert_eq!(desc.input_parameters, 2);
            assert_eq!(desc.output_parameters, 2);
            assert_eq!(desc.constant_buffers, 0);
            assert_eq!(desc.instruction_count, 2);
            let rel_refl: FnRelease = vslot(reflector, 2);
            assert_eq!(rel_refl(reflector), 0);

            // Unknown strip flag bit fails cleanly.
            let mut err_blob: *mut D3dBlobComObject = 1usize as *mut D3dBlobComObject;
            assert_eq!(
                D3DStripShader(dxbc.as_ptr().cast(), dxbc.len(), 0x8000_0000, &mut err_blob),
                E_INVALIDARG
            );
            assert!(err_blob.is_null());
            assert_eq!(blob_release_impl(stripped_blob), 0);
        }
    }

    #[test]
    fn d3d_reflect_parses_rdef_stat_signatures_cbuffers_and_errors() {
        let dxbc = build_sample_dxbc_with_all_chunks();
        unsafe {
            // Invalid IID / null pointers / corrupt DXBC error handling.
            let mut out_refl: *mut c_void = 0xBEEFusize as *mut c_void;
            assert_eq!(
                D3DReflect(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    &IID_ID3DBLOB,
                    &mut out_refl
                ),
                E_NOINTERFACE
            );
            assert!(out_refl.is_null());
            assert_eq!(
                D3DReflect(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    ptr::null_mut()
                ),
                E_POINTER
            );
            assert_eq!(
                D3DReflect(
                    b"NOT_DXBC".as_ptr().cast(),
                    8,
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut out_refl
                ),
                E_INVALIDARG
            );

            // D3D12 reflection on full container.
            assert_eq!(
                D3DReflect(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut out_refl
                ),
                S_OK
            );
            assert!(!out_refl.is_null());

            let qi: FnQi = vslot(out_refl, 0);
            let add_ref: FnAddRef = vslot(out_refl, 1);
            let release: FnRelease = vslot(out_refl, 2);
            let get_desc: FnGetShaderDesc = vslot(out_refl, 3);
            let get_cb_idx: FnGetCbByIdx = vslot(out_refl, 4);
            let get_cb_name: FnGetCbByName = vslot(out_refl, 5);
            let get_rb_desc: FnGetRbDesc = vslot(out_refl, 6);
            let get_in_param: FnGetSigDesc = vslot(out_refl, 7);
            let get_out_param: FnGetSigDesc = vslot(out_refl, 8);
            let get_rb_name: FnGetRbByName = vslot(out_refl, 11);
            let get_mov: FnGetU32 = vslot(out_refl, 12);
            let get_min_fl: FnGetMinFl = vslot(out_refl, 19);
            let get_tg: FnGetTgSize = vslot(out_refl, 20);

            let mut desc = std::mem::zeroed::<D3dShaderDesc>();
            assert_eq!(get_desc(out_refl, &mut desc), S_OK);
            assert_eq!(desc.version, 0x0001_0050);
            assert_eq!(
                CStr::from_ptr(desc.creator.cast()).to_str().unwrap(),
                "AnotherLayer Test FXC 5.0"
            );
            assert_eq!(desc.constant_buffers, 1);
            assert_eq!(desc.bound_resources, 2);
            assert_eq!(desc.input_parameters, 2);
            assert_eq!(desc.output_parameters, 2);
            assert_eq!(desc.instruction_count, 42);
            assert_eq!(desc.temp_register_count, 4);
            assert_eq!(desc.dcl_count, 3);
            assert_eq!(desc.float_instruction_count, 30);
            assert_eq!(get_mov(out_refl), 1);

            let mut fl = 0u32;
            assert_eq!(get_min_fl(out_refl, &mut fl), S_OK);
            assert_eq!(fl, D3D_FEATURE_LEVEL_11_0);
            let (mut x, mut y, mut z) = (99u32, 99u32, 99u32);
            assert_eq!(get_tg(out_refl, &mut x, &mut y, &mut z), 0);
            assert_eq!((x, y, z), (0, 0, 0));

            // Input & output signature descriptors + out-of-range error check.
            let mut sig = std::mem::zeroed::<D3dSignatureParameterDesc>();
            assert_eq!(get_in_param(out_refl, 0, &mut sig), S_OK);
            assert_eq!(
                CStr::from_ptr(sig.semantic_name.cast()).to_str().unwrap(),
                "POSITION"
            );
            assert_eq!(sig.mask, 0x0F);
            assert_eq!(get_in_param(out_refl, 1, &mut sig), S_OK);
            assert_eq!(
                CStr::from_ptr(sig.semantic_name.cast()).to_str().unwrap(),
                "TEXCOORD"
            );
            assert_eq!(sig.register, 1);
            assert_eq!(sig.mask, 0x03);
            assert_eq!(get_in_param(out_refl, 2, &mut sig), E_INVALIDARG);

            assert_eq!(get_out_param(out_refl, 0, &mut sig), S_OK);
            assert_eq!(
                CStr::from_ptr(sig.semantic_name.cast()).to_str().unwrap(),
                "SV_Position"
            );
            assert_eq!(sig.system_value_type, 1);
            assert_eq!(get_out_param(out_refl, 9, &mut sig), E_INVALIDARG);

            // Constant buffer by index/name + out-of-range sentinel returns E_FAIL on GetDesc.
            let cb0 = get_cb_idx(out_refl, 0);
            let cb_get_desc: FnCbGetDesc = vslot(cb0, 0);
            let mut cb_desc = std::mem::zeroed::<D3dShaderBufferDesc>();
            assert_eq!(cb_get_desc(cb0, &mut cb_desc), S_OK);
            assert_eq!(
                CStr::from_ptr(cb_desc.name.cast()).to_str().unwrap(),
                "PerFrameCB"
            );
            assert_eq!(cb_desc.variables, 2);
            assert_eq!(cb_desc.size, 128);

            let cb_by_name = get_cb_name(out_refl, c"PerFrameCB".as_ptr().cast());
            assert_eq!(cb_by_name, cb0);

            let cb_oob = get_cb_idx(out_refl, 99);
            assert!(!cb_oob.is_null());
            assert_eq!(cb_get_desc(cb_oob, &mut cb_desc), E_FAIL);

            // Resource bindings (D3D12 48-byte desc) + out-of-range check.
            let mut rb12 = std::mem::zeroed::<D3d12ShaderInputBindDesc>();
            assert_eq!(
                get_rb_desc(
                    out_refl,
                    1,
                    (&mut rb12 as *mut D3d12ShaderInputBindDesc).cast()
                ),
                S_OK
            );
            assert_eq!(
                CStr::from_ptr(rb12.name.cast()).to_str().unwrap(),
                "g_AlbedoTex"
            );
            assert_eq!(rb12.bind_point, 3);
            assert_eq!(rb12.bind_count, 1);
            assert_eq!(
                get_rb_name(
                    out_refl,
                    c"g_AlbedoTex".as_ptr().cast(),
                    (&mut rb12 as *mut D3d12ShaderInputBindDesc).cast()
                ),
                S_OK
            );
            assert_eq!(
                get_rb_desc(
                    out_refl,
                    99,
                    (&mut rb12 as *mut D3d12ShaderInputBindDesc).cast()
                ),
                E_INVALIDARG
            );

            // QI for D3D11 interface on D3D12 reflection fails cleanly; Release drops to 0.
            let mut d3d11_qi_out: *mut c_void = 1usize as *mut c_void;
            assert_eq!(
                qi(out_refl, &IID_ID3D11_SHADER_REFLECTION, &mut d3d11_qi_out),
                E_NOINTERFACE
            );
            assert!(d3d11_qi_out.is_null());
            assert_eq!(add_ref(out_refl), 2);
            assert_eq!(release(out_refl), 1);
            assert_eq!(release(out_refl), 0);

            // Also test D3D11ShaderReflection (40-byte D3d11ShaderInputBindDesc) on live HLSL compile.
            let hlsl = "\
cbuffer Params : register(b0) { float4 tint; };\n\
Texture2D tex0 : register(t1);\n\
SamplerState samp0 : register(s0);\n\
float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n\
    return tex0.Sample(samp0, uv) * tint;\n\
}\n";
            let compiled = compile_hlsl_to_dxbc(
                hlsl,
                &HlslCompileOptions {
                    source_name: "reflect_ps.hlsl",
                    entry_point: "PSMain",
                    target: "ps_5_0",
                    defines: &[],
                    flags: 0,
                },
            )
            .expect("compile HLSL for reflection");

            let mut refl11: *mut c_void = ptr::null_mut();
            assert_eq!(
                D3DReflect(
                    compiled.as_ptr().cast(),
                    compiled.len(),
                    &IID_ID3D11_SHADER_REFLECTION,
                    &mut refl11
                ),
                S_OK
            );
            let get_desc11: FnGetShaderDesc = vslot(refl11, 3);
            let get_rb11: FnGetRbDesc = vslot(refl11, 6);
            let rel11: FnRelease = vslot(refl11, 2);

            let mut desc11 = std::mem::zeroed::<D3dShaderDesc>();
            assert_eq!(get_desc11(refl11, &mut desc11), S_OK);
            assert_eq!(desc11.version, 0x0000_0050);
            assert_eq!(desc11.constant_buffers, 1);
            assert_eq!(desc11.bound_resources, 3);
            assert_eq!(desc11.input_parameters, 2);
            assert_eq!(desc11.output_parameters, 1);
            assert!(desc11.instruction_count >= 2);

            let mut rb11 = std::mem::zeroed::<D3d11ShaderInputBindDesc>();
            assert_eq!(
                get_rb11(
                    refl11,
                    1,
                    (&mut rb11 as *mut D3d11ShaderInputBindDesc).cast()
                ),
                S_OK
            );
            assert_eq!(CStr::from_ptr(rb11.name.cast()).to_str().unwrap(), "samp0");
            assert_eq!(rb11.bind_point, 0);

            let get_rb11_by_name: FnGetRbByName = vslot(refl11, 11);
            assert_eq!(
                get_rb11_by_name(
                    refl11,
                    c"tex0".as_ptr().cast(),
                    (&mut rb11 as *mut D3d11ShaderInputBindDesc).cast()
                ),
                S_OK
            );
            assert_eq!(rb11.bind_point, 1);
            assert_eq!(rel11(refl11), 0);
        }
    }

    #[test]
    fn d3d_reflect_supports_isg1_rd11_compute_threadgroup_and_malformed_chunks() {
        // 1. Construct ISG1 (32-byte stride with Stream & MinPrecision) + RD11 SM5.1 (40-byte rb)
        // + compute SHEX (`cs_5_1`) with `dcl_thread_group 8, 4, 2`.
        let mut isg1 = Vec::new();
        isg1.extend_from_slice(&1u32.to_le_bytes()); // elem_count = 1
        isg1.extend_from_slice(&8u32.to_le_bytes()); // header_off = 8
        isg1.extend_from_slice(&2u32.to_le_bytes()); // stream = 2
        isg1.extend_from_slice(&(8u32 + 32u32).to_le_bytes()); // name_off = 40
        isg1.extend_from_slice(&0u32.to_le_bytes()); // semantic_index
        isg1.extend_from_slice(&0u32.to_le_bytes()); // system_value_type
        isg1.extend_from_slice(&1u32.to_le_bytes()); // component_type = UINT
        isg1.extend_from_slice(&0u32.to_le_bytes()); // register
        isg1.push(0x07); // mask = xyz
        isg1.push(0x07); // rw_mask
        isg1.extend_from_slice(&0u16.to_le_bytes()); // pad
        isg1.extend_from_slice(&4u32.to_le_bytes()); // min_precision = MIN_FLOAT_16
        isg1.extend_from_slice(b"SV_DispatchThreadID\0");

        // RD11 SM5.1 header (60 bytes) + 1 resource binding (40 bytes) + creator + resource name
        let mut rdef = Vec::new();
        let rb_off = 60u32;
        let name_off = 60u32 + 40u32;
        let creator_off = name_off + 9; // "g_OutBuf\0"
        rdef.extend_from_slice(&0u32.to_le_bytes()); // cb_count
        rdef.extend_from_slice(&0u32.to_le_bytes()); // cb_offset
        rdef.extend_from_slice(&1u32.to_le_bytes()); // rb_count
        rdef.extend_from_slice(&rb_off.to_le_bytes()); // rb_offset
        rdef.extend_from_slice(&((5u32 << 16) | 0x0501u32).to_le_bytes()); // cs_5_1
        rdef.extend_from_slice(&0u32.to_le_bytes()); // flags
        rdef.extend_from_slice(&creator_off.to_le_bytes());
        rdef.extend_from_slice(b"RD11");
        rdef.extend_from_slice(&60u32.to_le_bytes());
        rdef.extend_from_slice(&24u32.to_le_bytes());
        rdef.extend_from_slice(&40u32.to_le_bytes());
        rdef.extend_from_slice(&40u32.to_le_bytes());
        rdef.extend_from_slice(&[0u8; 12]);
        // 40-byte SM5.1 resource binding
        rdef.extend_from_slice(&name_off.to_le_bytes());
        rdef.extend_from_slice(&4u32.to_le_bytes()); // UAV_RWTYPED
        rdef.extend_from_slice(&5u32.to_le_bytes()); // FLOAT
        rdef.extend_from_slice(&1u32.to_le_bytes()); // BUFFER
        rdef.extend_from_slice(&0u32.to_le_bytes()); // num_samples
        rdef.extend_from_slice(&2u32.to_le_bytes()); // bind_point = u2
        rdef.extend_from_slice(&1u32.to_le_bytes()); // bind_count = 1
        rdef.extend_from_slice(&0u32.to_le_bytes()); // flags
        rdef.extend_from_slice(&3u32.to_le_bytes()); // space = 3
        rdef.extend_from_slice(&7u32.to_le_bytes()); // uID = 7
        rdef.extend_from_slice(b"g_OutBuf\0");
        rdef.extend_from_slice(b"AnotherLayer CS 5.1\0");

        // Compute SHEX (`cs_5_1`): dcl_thread_group 8, 4, 2 + sync + ret
        let shex_words: [u32; 8] = [
            0x0005_0051,
            8,
            (4 << 24) | 0x9B,
            8,
            4,
            2,
            (1 << 24) | 0xBE,
            (1 << 24) | 0x3E,
        ];
        let mut shex = Vec::with_capacity(shex_words.len() * 4);
        for w in shex_words {
            shex.extend_from_slice(&w.to_le_bytes());
        }
        let sfi0 = 0x0000_0042u64.to_le_bytes();

        let dxbc = build_dxbc_container_md5(
            1,
            0,
            &[
                (b"RDEF", &rdef),
                (b"ISG1", &isg1),
                (b"SHEX", &shex),
                (b"SFI0", &sfi0),
            ],
        )
        .unwrap();

        unsafe {
            let mut refl: *mut c_void = ptr::null_mut();
            assert_eq!(
                D3DReflect(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut refl
                ),
                S_OK
            );
            let get_desc: FnGetShaderDesc = vslot(refl, 3);
            let get_rb: FnGetRbDesc = vslot(refl, 6);
            let get_in: FnGetSigDesc = vslot(refl, 7);
            let get_tg: FnGetTgSize = vslot(refl, 20);
            let get_req: abi_fn!(fn(*mut c_void) -> u64) = vslot(refl, 21);
            let release: FnRelease = vslot(refl, 2);

            let mut desc = std::mem::zeroed::<D3dShaderDesc>();
            assert_eq!(get_desc(refl, &mut desc), S_OK);
            assert_eq!(desc.version, 0x0005_0051);
            assert_eq!(desc.c_barrier_instructions, 1);
            assert_eq!(desc.instruction_count, 2);

            let mut sig = std::mem::zeroed::<D3dSignatureParameterDesc>();
            assert_eq!(get_in(refl, 0, &mut sig), S_OK);
            assert_eq!(sig.stream, 2);
            assert_eq!(sig.min_precision, 4);

            let mut rb12 = std::mem::zeroed::<D3d12ShaderInputBindDesc>();
            assert_eq!(
                get_rb(refl, 0, (&mut rb12 as *mut D3d12ShaderInputBindDesc).cast()),
                S_OK
            );
            assert_eq!(rb12.space, 3);
            assert_eq!(rb12.u_id, 7);

            let (mut x, mut y, mut z) = (0, 0, 0);
            assert_eq!(get_tg(refl, &mut x, &mut y, &mut z), 64);
            assert_eq!((x, y, z), (8, 4, 2));
            assert_eq!(get_req(refl), 0x42);
            assert_eq!(release(refl), 0);
        }

        // Malformed inner chunks inside an otherwise valid DXBC header fail cleanly with E_INVALIDARG.
        let bad_stat_dxbc = build_dxbc_container_md5(1, 0, &[(b"STAT", &[1, 2, 3, 4])]).unwrap();
        let mut out_bad: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                D3DReflect(
                    bad_stat_dxbc.as_ptr().cast(),
                    bad_stat_dxbc.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut out_bad,
                )
            },
            E_INVALIDARG
        );
        assert!(out_bad.is_null());

        let bad_isgn_dxbc =
            build_dxbc_container_md5(1, 0, &[(b"ISGN", &[1, 0, 0, 0, 8, 0, 0, 0])]).unwrap();
        assert_eq!(
            unsafe {
                D3DReflect(
                    bad_isgn_dxbc.as_ptr().cast(),
                    bad_isgn_dxbc.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut out_bad,
                )
            },
            E_INVALIDARG
        );
    }

    #[test]
    fn dxbc_reflection_rejects_sm5_customdata_overflow_and_rd11_header_overlap() {
        // 1. SM5 customdata (opcode 0x6B, inst_len=0) with u32::MAX extended length.
        let shex_words: [u32; 4] = [0x0001_0050, 4, 0x0000_006B, u32::MAX];
        let mut shex = Vec::with_capacity(16);
        for w in shex_words {
            shex.extend_from_slice(&w.to_le_bytes());
        }
        let bad_custom = build_dxbc_container_md5(1, 0, &[(b"SHEX", &shex)]).unwrap();
        let mut out_refl: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                D3DReflect(
                    bad_custom.as_ptr().cast(),
                    bad_custom.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut out_refl,
                )
            },
            E_INVALIDARG
        );
        assert!(out_refl.is_null());

        // 2. RD11 extended header with rb_offset pointing inside the 60-byte header.
        let mut rdef = Vec::new();
        rdef.extend_from_slice(&0u32.to_le_bytes()); // cb_count
        rdef.extend_from_slice(&0u32.to_le_bytes()); // cb_offset
        rdef.extend_from_slice(&1u32.to_le_bytes()); // rb_count
        rdef.extend_from_slice(&32u32.to_le_bytes()); // rb_offset overlaps RD11 header (< 60)
        rdef.extend_from_slice(&((5u32 << 16) | 0x0501u32).to_le_bytes()); // cs_5_1
        rdef.extend_from_slice(&0u32.to_le_bytes()); // flags
        rdef.extend_from_slice(&0u32.to_le_bytes()); // creator_off
        rdef.extend_from_slice(b"RD11");
        rdef.extend_from_slice(&[0u8; 68]); // pad past rb_offset + 40
        let bad_rd11 = build_dxbc_container_md5(1, 0, &[(b"RDEF", &rdef)]).unwrap();
        assert_eq!(
            unsafe {
                D3DReflect(
                    bad_rd11.as_ptr().cast(),
                    bad_rd11.len(),
                    &IID_ID3D12_SHADER_REFLECTION,
                    &mut out_refl,
                )
            },
            E_INVALIDARG
        );
        assert!(out_refl.is_null());
    }

    #[test]
    fn dxbc_malformed_container_fuzz_1000_no_panics_no_leaks() {
        let seed_dxbc = build_sample_dxbc_with_all_chunks();
        let mut state: u64 = 0xD3DC_0699_CAFE_BABE;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let parts = [
            D3D_BLOB_INPUT_SIGNATURE_BLOB,
            D3D_BLOB_OUTPUT_SIGNATURE_BLOB,
            D3D_BLOB_INPUT_AND_OUTPUT_SIGNATURE_BLOB,
            D3D_BLOB_PATCH_CONSTANT_SIGNATURE_BLOB,
            D3D_BLOB_ALL_SIGNATURE_BLOB,
            D3D_BLOB_ROOT_SIGNATURE,
            D3D_BLOB_DEBUG_INFO,
            D3D_BLOB_PRIVATE_DATA,
            0xDEAD_BEEF,
        ];

        for i in 0..1000usize {
            let buf: Vec<u8> = match i % 5 {
                0 => {
                    // Mutated valid DXBC container.
                    let mut m = seed_dxbc.clone();
                    let flips = 1 + ((next_u64() % 8) as usize);
                    for _ in 0..flips {
                        let pos = (next_u64() as usize) % m.len();
                        m[pos] ^= (next_u64() & 0xFF) as u8;
                    }
                    m
                }
                1 => {
                    // Truncated valid DXBC container.
                    let cut = (next_u64() as usize) % seed_dxbc.len().max(1);
                    seed_dxbc[..cut].to_vec()
                }
                2 => {
                    // Crafted DXBC header with arbitrary total_size / chunk_count.
                    let mut m = vec![0u8; 32 + ((next_u64() % 64) as usize)];
                    m[0..4].copy_from_slice(b"DXBC");
                    let total = (next_u64() & 0xFFFF_FFFF) as u32;
                    let count = (next_u64() & 0xFFFF_FFFF) as u32;
                    m[24..28].copy_from_slice(&total.to_le_bytes());
                    m[28..32].copy_from_slice(&count.to_le_bytes());
                    for b in &mut m[32..] {
                        *b = (next_u64() & 0xFF) as u8;
                    }
                    m
                }
                3 => {
                    // Rebuilt DXBC container with corrupted inner chunk payload.
                    let tag = [b"ISGN", b"OSGN", b"RDEF", b"STAT", b"SHEX"][i % 5];
                    let len = (next_u64() % 80) as usize;
                    let mut payload = vec![0u8; len];
                    for b in &mut payload {
                        *b = (next_u64() & 0xFF) as u8;
                    }
                    build_dxbc_container_md5(1, 0, &[(tag, &payload)]).unwrap_or_default()
                }
                _ => {
                    // Pure random bytes.
                    let len = (next_u64() % 128) as usize;
                    let mut r = vec![0u8; len];
                    for b in &mut r {
                        *b = (next_u64() & 0xFF) as u8;
                    }
                    r
                }
            };

            let _ = parse_dxbc_view(&buf);
            let _ = verify_dxbc_md5(&buf);
            let _ = get_dxbc_blob_part_bytes(&buf, parts[i % parts.len()], 0);
            let _ = strip_dxbc_shader_bytes(&buf, (i as u32) & D3DCOMPILER_STRIP_KNOWN_MASK);

            unsafe {
                let mut part_blob: *mut D3dBlobComObject = ptr::null_mut();
                let hr_part = D3DGetBlobPart(
                    buf.as_ptr().cast(),
                    buf.len(),
                    parts[i % parts.len()],
                    0,
                    &mut part_blob,
                );
                if hr_part == S_OK {
                    assert!(!part_blob.is_null());
                    assert_eq!(blob_release_impl(part_blob), 0);
                } else {
                    assert!(part_blob.is_null());
                }

                let mut stripped_blob: *mut D3dBlobComObject = ptr::null_mut();
                let hr_strip = D3DStripShader(
                    buf.as_ptr().cast(),
                    buf.len(),
                    (i as u32) & D3DCOMPILER_STRIP_KNOWN_MASK,
                    &mut stripped_blob,
                );
                if hr_strip == S_OK {
                    assert!(!stripped_blob.is_null());
                    assert_eq!(blob_release_impl(stripped_blob), 0);
                } else {
                    assert!(stripped_blob.is_null());
                }

                let mut refl: *mut c_void = ptr::null_mut();
                let iid = if (i & 1) == 0 {
                    &IID_ID3D12_SHADER_REFLECTION
                } else {
                    &IID_ID3D11_SHADER_REFLECTION
                };
                let hr_refl = D3DReflect(buf.as_ptr().cast(), buf.len(), iid, &mut refl);
                if hr_refl == S_OK {
                    assert!(!refl.is_null());
                    let rel: FnRelease = vslot(refl, 2);
                    assert_eq!(rel(refl), 0);
                } else {
                    assert!(refl.is_null());
                }
            }
        }
    }
}
