//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch12`) closing
//! the missing OS, CRT, MSVC C++ runtime, and ConcRT exports surfaced by
//! official prebuilt Windows x64 `GPUOpen-Tools/compressonator` `V4.6.0`
//! (`compressonatorcli.exe`, MIT) and its side-by-side `Qt5Core.dll`,
//! `dxcompiler.dll`, and `opencv_world420.dll` binaries (plus shared ordinals
//! helping `cmake-gui.exe` and `assimp-vc145-mt.dll`).
//!
//! Built strictly from public Windows SDK and MSVC C++ runtime ABI specs
//! with zero external crates and zero host sandbox escapes.

use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;
use crate::win64_os_ext::{E_NOINTERFACE, E_NOTIMPL, E_POINTER, S_FALSE, S_OK};
use al_loader::canonical_module_name;
use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const D3D12_DLL: &str = "d3d12.dll";
const IMAGEHLP_DLL: &str = "imagehlp.dll";
const NETAPI32_DLL: &str = "netapi32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const GDI32_DLL: &str = "gdi32.dll";
const USER32_DLL: &str = "user32.dll";
const WINMM_DLL: &str = "winmm.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";
const OLE32_DLL: &str = "ole32.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const MFPLAT_DLL: &str = "mfplat.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const CONCRT140_DLL: &str = "concrt140.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const ENOMEM: i32 = 12;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

const TIMERR_NOERROR: u32 = 0;
const TIMERR_NOCANDO: u32 = 97;

// MSVC x64 `ios_base` / `basic_ios` / `basic_istream` offsets (matching batches 10 & 11).
const IOS_STATE_OFFSET: usize = 0x10;
const IOS_FMTFL_OFFSET: usize = 0x18;
const IOS_RDBUF_OFFSET: usize = 0x48;
const ISTREAM_GCOUNT_OFFSET: usize = 0x08;

const IOS_EOFBIT: i32 = 1;
const IOS_FAILBIT: i32 = 2;
const IOS_BADBIT: i32 = 4;
const IOS_SKIPWS: i32 = 0x0001;
const IOS_DEC: i32 = 0x0200;
const IOS_OCT: i32 = 0x0400;
const IOS_HEX: i32 = 0x0800;
const IOS_BASEFIELD: i32 = IOS_OCT | IOS_DEC | IOS_HEX;
const IOS_BOOLALPHA: i32 = 0x4000;

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

macro_rules! hcb12_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn read_cstr_bounded(p: *const u8, max_len: usize) -> Option<String> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_len {
        let b = ptr::read_unaligned(p.add(i));
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

unsafe fn read_wstr_bounded(p: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let u = ptr::read_unaligned(p.add(i));
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

unsafe fn resolve_ios_vbase(this: *mut c_void) -> Option<*mut u8> {
    if !is_valid_mut_ptr(this) {
        return None;
    }
    let vbtable = ptr::read_unaligned(this.cast::<*const i32>());
    if !is_valid_ptr(vbtable) {
        return None;
    }
    let ios_off = ptr::read_unaligned(vbtable.add(1));
    if (0..=4096).contains(&ios_off) {
        Some(this.cast::<u8>().add(ios_off as usize))
    } else {
        None
    }
}

unsafe fn ios_setstate(ios: *mut u8, bits: i32) {
    if !is_valid_mut_ptr(ios) {
        return;
    }
    let cur = ptr::read_unaligned(ios.add(IOS_STATE_OFFSET).cast::<i32>());
    ptr::write_unaligned(ios.add(IOS_STATE_OFFSET).cast::<i32>(), cur | bits);
}

unsafe fn ios_good(ios: *const u8) -> bool {
    if !is_valid_ptr(ios) {
        return false;
    }
    ptr::read_unaligned(ios.add(IOS_STATE_OFFSET).cast::<i32>()) == 0
}

unsafe fn ios_rdbuf(ios: *const u8) -> *mut c_void {
    if !is_valid_ptr(ios) {
        return ptr::null_mut();
    }
    ptr::read_unaligned(ios.add(IOS_RDBUF_OFFSET).cast::<*mut c_void>())
}

unsafe fn call_wsb_sputc(sb: *mut c_void, ch: u16) -> u16 {
    if !is_valid_mut_ptr(sb) {
        return 0xFFFF;
    }
    let base = sb.cast::<u8>();
    let pptr_slot = ptr::read_unaligned(base.add(0x40).cast::<*mut *mut u16>());
    let pcount_slot = ptr::read_unaligned(base.add(0x58).cast::<*mut i32>());
    if is_valid_mut_ptr(pptr_slot) && is_valid_mut_ptr(pcount_slot) {
        let count = ptr::read_unaligned(pcount_slot);
        let pptr = ptr::read_unaligned(pptr_slot);
        if count > 0 && is_valid_mut_ptr(pptr) {
            ptr::write_unaligned(pptr, ch);
            ptr::write_unaligned(pptr_slot, pptr.add(1));
            ptr::write_unaligned(pcount_slot, count - 1);
            return ch;
        }
    }
    let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return 0xFFFF;
    }
    // MSVC `basic_streambuf<wchar_t>::overflow` is vtable slot 3.
    let overflow_addr = ptr::read_unaligned(vtbl.add(3));
    if overflow_addr == 0 {
        return 0xFFFF;
    }
    #[cfg(target_arch = "x86_64")]
    let overflow: unsafe extern "win64" fn(*mut c_void, u16) -> u16 =
        std::mem::transmute(overflow_addr);
    #[cfg(not(target_arch = "x86_64"))]
    let overflow: unsafe extern "C" fn(*mut c_void, u16) -> u16 =
        std::mem::transmute(overflow_addr);
    overflow(sb, ch)
}

unsafe fn call_sb_sgetc(sb: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(sb) {
        return -1;
    }
    let base = sb.cast::<u8>();
    let gptr_slot = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>());
    let gcount_slot = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_mut_ptr(gptr_slot) && is_valid_mut_ptr(gcount_slot) {
        let count = ptr::read_unaligned(gcount_slot);
        let gptr = ptr::read_unaligned(gptr_slot);
        if count > 0 && is_valid_ptr(gptr) {
            return i32::from(ptr::read_unaligned(gptr));
        }
    }
    let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return -1;
    }
    let underflow_addr = ptr::read_unaligned(vtbl.add(6));
    if underflow_addr == 0 {
        return -1;
    }
    #[cfg(target_arch = "x86_64")]
    let underflow: unsafe extern "win64" fn(*mut c_void) -> i32 =
        std::mem::transmute(underflow_addr);
    #[cfg(not(target_arch = "x86_64"))]
    let underflow: unsafe extern "C" fn(*mut c_void) -> i32 = std::mem::transmute(underflow_addr);
    underflow(sb)
}

unsafe fn call_sb_sbumpc(sb: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(sb) {
        return -1;
    }
    let base = sb.cast::<u8>();
    let gptr_slot = ptr::read_unaligned(base.add(0x38).cast::<*mut *mut u8>());
    let gcount_slot = ptr::read_unaligned(base.add(0x50).cast::<*mut i32>());
    if is_valid_mut_ptr(gptr_slot) && is_valid_mut_ptr(gcount_slot) {
        let count = ptr::read_unaligned(gcount_slot);
        let gptr = ptr::read_unaligned(gptr_slot);
        if count > 0 && is_valid_ptr(gptr) {
            let b = ptr::read_unaligned(gptr);
            ptr::write_unaligned(gptr_slot, gptr.add(1));
            ptr::write_unaligned(gcount_slot, count - 1);
            return i32::from(b);
        }
    }
    let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return -1;
    }
    let uflow_addr = ptr::read_unaligned(vtbl.add(7));
    if uflow_addr == 0 {
        return -1;
    }
    #[cfg(target_arch = "x86_64")]
    let uflow: unsafe extern "win64" fn(*mut c_void) -> i32 = std::mem::transmute(uflow_addr);
    #[cfg(not(target_arch = "x86_64"))]
    let uflow: unsafe extern "C" fn(*mut c_void) -> i32 = std::mem::transmute(uflow_addr);
    uflow(sb)
}

unsafe fn call_sb_sputn(sb: *mut c_void, data: *const u8, count: i64) -> i64 {
    if !is_valid_mut_ptr(sb) || count <= 0 || !is_valid_ptr(data) {
        return 0;
    }
    let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
    if is_valid_ptr(vtbl) {
        // MSVC `basic_streambuf<char>::xsputn` is vtable slot 5.
        let xsputn_addr = ptr::read_unaligned(vtbl.add(5));
        if xsputn_addr != 0 {
            #[cfg(target_arch = "x86_64")]
            let xsputn: unsafe extern "win64" fn(*mut c_void, *const u8, i64) -> i64 =
                std::mem::transmute(xsputn_addr);
            #[cfg(not(target_arch = "x86_64"))]
            let xsputn: unsafe extern "C" fn(*mut c_void, *const u8, i64) -> i64 =
                std::mem::transmute(xsputn_addr);
            return xsputn(sb, data, count);
        }
    }
    0
}

// ============================================================================
// 1. CRT exports (`ucrtbase.dll` / `msvcrt.dll`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LdivT {
    pub quot: i32,
    pub rem: i32,
}

static TERMINATE_HANDLER: AtomicUsize = AtomicUsize::new(0);
static TEMPNAM_SEQ: AtomicU64 = AtomicU64::new(1);

hcb12_abi_fn!(pub hle_dupenv_s(
    buffer: *mut *mut u8,
    number_of_elements: *mut usize,
    varname: *const u8,
) -> i32 {
    if !is_valid_mut_ptr(buffer) {
        return EINVAL;
    }
    ptr::write_unaligned(buffer, ptr::null_mut());
    if is_valid_mut_ptr(number_of_elements) {
        ptr::write_unaligned(number_of_elements, 0);
    }
    let Some(name) = read_cstr_bounded(varname, 4096) else {
        return EINVAL;
    };
    if name.is_empty() {
        return EINVAL;
    }
    match std::env::var_os(&name) {
        Some(val) => {
            let s = val.to_string_lossy();
            let bytes = s.as_bytes();
            let need = bytes.len() + 1;
            let mem = malloc(need).cast::<u8>();
            if mem.is_null() {
                return ENOMEM;
            }
            ptr::copy_nonoverlapping(bytes.as_ptr(), mem, bytes.len());
            ptr::write_unaligned(mem.add(bytes.len()), 0);
            ptr::write_unaligned(buffer, mem);
            if is_valid_mut_ptr(number_of_elements) {
                ptr::write_unaligned(number_of_elements, need);
            }
            0
        }
        None => 0,
    }
});

hcb12_abi_fn!(pub hle_recalloc(
    memblock: *mut c_void,
    num: usize,
    size: usize,
) -> *mut c_void {
    let Some(total) = num.checked_mul(size) else {
        return ptr::null_mut();
    };
    if memblock.is_null() {
        let p = malloc(total.max(1));
        if !p.is_null() && total > 0 {
            ptr::write_bytes(p.cast::<u8>(), 0, total);
        }
        return p;
    }
    if total == 0 {
        free(memblock);
        return ptr::null_mut();
    }
    // We cannot query exact previous allocation size portably without tracking,
    // so allocate and zero? No, realloc preserves existing contents. For callers
    // growing arrays, realloc returns a valid block holding the old contents.
    realloc(memblock, total)
});

hcb12_abi_fn!(pub hle_wsopen_dispatch(
    path: *const u16,
    oflag: i32,
    shflag: i32,
    pmode: i32,
    pfh: *mut i32,
    _bsecure: i32,
) -> i32 {
    super::cli_batch17_ext::hle_crt_wsopen_s(pfh, path, oflag, shflag, pmode)
});

hcb12_abi_fn!(pub hle_wgetdcwd(
    _drive: i32,
    buffer: *mut u16,
    maxlen: i32,
) -> *mut u16 {
    let cwd = std::env::current_dir()
        .map(|p| p.to_string_lossy().replace('/', "\\"))
        .unwrap_or_else(|_| "D:\\".to_owned());
    let wide: Vec<u16> = cwd.encode_utf16().chain(std::iter::once(0)).collect();
    if buffer.is_null() {
        let cap = if maxlen > 0 {
            (maxlen as usize).max(wide.len())
        } else {
            wide.len()
        };
        let bytes = cap * 2;
        let mem = malloc(bytes).cast::<u16>();
        if mem.is_null() {
            return ptr::null_mut();
        }
        ptr::copy_nonoverlapping(wide.as_ptr(), mem, wide.len());
        return mem;
    }
    if !is_valid_mut_ptr(buffer) || maxlen <= 0 || wide.len() > maxlen as usize {
        return ptr::null_mut();
    }
    ptr::copy_nonoverlapping(wide.as_ptr(), buffer, wide.len());
    buffer
});

hcb12_abi_fn!(pub hle_wgetenv_s(
    required_count: *mut usize,
    buffer: *mut u16,
    number_of_elements: usize,
    varname: *const u16,
) -> i32 {
    if !is_valid_mut_ptr(required_count) {
        return EINVAL;
    }
    ptr::write_unaligned(required_count, 0);
    if number_of_elements > 0 && !is_valid_mut_ptr(buffer) {
        return EINVAL;
    }
    let Some(name) = read_wstr_bounded(varname, 4096) else {
        return EINVAL;
    };
    if name.is_empty() {
        return EINVAL;
    }
    match std::env::var_os(&name) {
        Some(val) => {
            let s = val.to_string_lossy();
            let wide: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
            ptr::write_unaligned(required_count, wide.len());
            if number_of_elements == 0 {
                return 0;
            }
            if wide.len() > number_of_elements {
                return ERANGE;
            }
            ptr::copy_nonoverlapping(wide.as_ptr(), buffer, wide.len());
            0
        }
        None => {
            if number_of_elements > 0 && is_valid_mut_ptr(buffer) {
                ptr::write_unaligned(buffer, 0);
            }
            0
        }
    }
});

hcb12_abi_fn!(pub hle_get_tzname(
    preturn: *mut usize,
    name: *mut u8,
    size_in_bytes: usize,
    index: i32,
) -> i32 {
    if !is_valid_mut_ptr(preturn) || (index != 0 && index != 1) {
        return EINVAL;
    }
    let tz = b"UTC\0";
    ptr::write_unaligned(preturn, tz.len());
    if name.is_null() && size_in_bytes == 0 {
        return 0;
    }
    if !is_valid_mut_ptr(name) {
        return EINVAL;
    }
    if size_in_bytes < tz.len() {
        return ERANGE;
    }
    ptr::copy_nonoverlapping(tz.as_ptr(), name, tz.len());
    0
});

pub(crate) fn current_terminate_handler() -> *const c_void {
    TERMINATE_HANDLER.load(Ordering::Acquire) as *const c_void
}

hcb12_abi_fn!(pub hle_set_terminate(func: *const c_void) -> *const c_void {
    TERMINATE_HANDLER.swap(func as usize, Ordering::AcqRel) as *const c_void
});

hcb12_abi_fn!(pub hle_tempnam(dir: *const u8, prefix: *const u8) -> *mut u8 {
    let dir_s = read_cstr_bounded(dir, 4096)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "D:\\tmp".to_owned());
    let pfx = read_cstr_bounded(prefix, 64).unwrap_or_else(|| "al".to_owned());
    let seq = TEMPNAM_SEQ.fetch_add(1, Ordering::Relaxed);
    let sep = if dir_s.ends_with('\\') || dir_s.ends_with('/') {
        ""
    } else {
        "\\"
    };
    let full = format!("{dir_s}{sep}{pfx}_{seq}");
    let bytes = full.as_bytes();
    let mem = malloc(bytes.len() + 1).cast::<u8>();
    if mem.is_null() {
        return ptr::null_mut();
    }
    ptr::copy_nonoverlapping(bytes.as_ptr(), mem, bytes.len());
    ptr::write_unaligned(mem.add(bytes.len()), 0);
    mem
});

hcb12_abi_fn!(pub hle_ldiv(numer: i32, denom: i32) -> LdivT {
    if denom == 0 {
        return LdivT { quot: 0, rem: 0 };
    }
    LdivT {
        quot: numer.wrapping_div(denom),
        rem: numer.wrapping_rem(denom),
    }
});

// ============================================================================
// 2. `d3d12.dll` ordinal forwarders (`#101`, `#102`)
// ============================================================================

hcb12_abi_fn!(pub hle_d3d12_ord101_create_device(
    _adapter: *mut c_void,
    _min_feature_level: u32,
    _riid: *const Guid,
    pp_device: *mut *mut c_void,
) -> i32 {
    if pp_device.is_null() {
        // Microsoft contract: NULL `ppDevice` probes D3D12 support.
        return S_FALSE;
    }
    if is_valid_mut_ptr(pp_device) {
        ptr::write_unaligned(pp_device, ptr::null_mut());
    }
    E_NOTIMPL
});

hcb12_abi_fn!(pub hle_d3d12_ord102_get_debug_interface(
    _riid: *const Guid,
    ppv_debug: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv_debug) {
        ptr::write_unaligned(ppv_debug, ptr::null_mut());
    }
    E_NOINTERFACE
});

// ============================================================================
// 3. `imagehlp.dll` PE inspection helpers
// ============================================================================

#[repr(C)]
pub struct ImageDosHeader {
    pub e_magic: u16,
    _pad: [u16; 29],
    pub e_lfanew: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageDataDirectory {
    pub virtual_address: u32,
    pub size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageSectionHeader {
    pub name: [u8; 8],
    pub virtual_size: u32,
    pub virtual_address: u32,
    pub size_of_raw_data: u32,
    pub pointer_to_raw_data: u32,
    pub pointer_to_relocations: u32,
    pub pointer_to_linenumbers: u32,
    pub number_of_relocations: u16,
    pub number_of_linenumbers: u16,
    pub characteristics: u32,
}

/// Win64 `LOADED_IMAGE` layout matching `<imagehlp.h>`.
#[repr(C)]
pub struct LoadedImage {
    pub module_name: *mut u8,
    pub h_file: *mut c_void,
    pub mapped_address: *mut u8,
    pub file_header: *mut u8,
    pub last_rva_section: *mut ImageSectionHeader,
    pub number_of_sections: u32,
    pub _pad0: u32,
    pub sections: *mut ImageSectionHeader,
    pub characteristics: u32,
    pub f_system_image: u8,
    pub f_dos_image: u8,
    pub f_read_only: u8,
    pub version: u8,
    pub links_flink: *mut c_void,
    pub links_blink: *mut c_void,
    pub size_of_image: u32,
    pub _pad1: u32,
}

unsafe fn pe_headers_from_base(
    base: *const u8,
) -> Option<(*const u8, u16, usize, *const ImageSectionHeader)> {
    if !is_valid_ptr(base) {
        return None;
    }
    let magic = ptr::read_unaligned(base.cast::<u16>());
    if magic != 0x5A4D {
        return None;
    }
    let e_lfanew = ptr::read_unaligned(base.add(0x3C).cast::<i32>());
    if !(0..0x10_0000).contains(&e_lfanew) {
        return None;
    }
    let nt = base.add(e_lfanew as usize);
    let sig = ptr::read_unaligned(nt.cast::<u32>());
    if sig != 0x0000_4550 {
        return None;
    }
    let num_sects = ptr::read_unaligned(nt.add(6).cast::<u16>());
    let opt_size = ptr::read_unaligned(nt.add(20).cast::<u16>()) as usize;
    let sects = nt.add(24 + opt_size).cast::<ImageSectionHeader>();
    Some((nt, num_sects, opt_size, sects))
}

unsafe fn rva_to_va_inner(
    nt: *const u8,
    base: *const u8,
    rva: u32,
    last_rva_section: *mut *mut ImageSectionHeader,
) -> *mut c_void {
    let num_sects = ptr::read_unaligned(nt.add(6).cast::<u16>());
    let opt_size = ptr::read_unaligned(nt.add(20).cast::<u16>()) as usize;
    let sects = nt.add(24 + opt_size).cast::<ImageSectionHeader>();
    for i in 0..num_sects as usize {
        let s = sects.add(i);
        let sh = ptr::read_unaligned(s);
        let span = sh.virtual_size.max(sh.size_of_raw_data);
        if rva >= sh.virtual_address && rva < sh.virtual_address.saturating_add(span) {
            if is_valid_mut_ptr(last_rva_section) {
                ptr::write_unaligned(last_rva_section, s.cast_mut());
            }
            let off = sh
                .pointer_to_raw_data
                .saturating_add(rva - sh.virtual_address);
            return base.add(off as usize).cast_mut().cast();
        }
    }
    ptr::null_mut()
}

hcb12_abi_fn!(pub hle_image_rva_to_va(
    nt_headers: *const u8,
    base: *const u8,
    rva: u32,
    last_rva_section: *mut *mut ImageSectionHeader,
) -> *mut c_void {
    if !is_valid_ptr(nt_headers) || !is_valid_ptr(base) {
        return ptr::null_mut();
    }
    if ptr::read_unaligned(nt_headers.cast::<u32>()) != 0x0000_4550 {
        return ptr::null_mut();
    }
    rva_to_va_inner(nt_headers, base, rva, last_rva_section)
});

hcb12_abi_fn!(pub hle_image_directory_entry_to_data(
    base: *const u8,
    mapped_as_image: u8,
    directory_entry: u16,
    size: *mut u32,
) -> *mut c_void {
    if is_valid_mut_ptr(size) {
        ptr::write_unaligned(size, 0);
    }
    let Some((nt, _, _, _)) = pe_headers_from_base(base) else {
        return ptr::null_mut();
    };
    let opt = nt.add(24);
    let opt_magic = ptr::read_unaligned(opt.cast::<u16>());
    let (dd_offset, max_entries) = match opt_magic {
        0x010B => (96usize, ptr::read_unaligned(opt.add(92).cast::<u32>())),
        0x020B => (112usize, ptr::read_unaligned(opt.add(108).cast::<u32>())),
        _ => return ptr::null_mut(),
    };
    if u32::from(directory_entry) >= max_entries || directory_entry >= 16 {
        return ptr::null_mut();
    }
    let dd = ptr::read_unaligned(
        opt.add(dd_offset + (directory_entry as usize) * 8)
            .cast::<ImageDataDirectory>(),
    );
    if dd.virtual_address == 0 {
        return ptr::null_mut();
    }
    if is_valid_mut_ptr(size) {
        ptr::write_unaligned(size, dd.size);
    }
    if mapped_as_image != 0 {
        base.add(dd.virtual_address as usize).cast_mut().cast()
    } else {
        rva_to_va_inner(nt, base, dd.virtual_address, ptr::null_mut())
    }
});

hcb12_abi_fn!(pub hle_map_and_load(
    image_name: *const u8,
    _dll_path: *const u8,
    loaded_image: *mut LoadedImage,
    _dot_dll: i32,
    read_only: i32,
) -> i32 {
    if !is_valid_mut_ptr(loaded_image) {
        return 0;
    }
    let Some(name) = read_cstr_bounded(image_name, 4096) else {
        return 0;
    };
    let norm = name.replace('\\', "/");
    let Ok(bytes) = std::fs::read(&norm) else {
        return 0;
    };
    if bytes.len() < 64 {
        return 0;
    }
    let buf = malloc(bytes.len()).cast::<u8>();
    if buf.is_null() {
        return 0;
    }
    ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
    let Some((nt, num_sects, opt_size, sects)) = pe_headers_from_base(buf) else {
        free(buf.cast());
        return 0;
    };
    let opt = nt.add(24);
    let opt_magic = ptr::read_unaligned(opt.cast::<u16>());
    let size_of_image = if opt_magic == 0x010B || opt_magic == 0x020B {
        ptr::read_unaligned(opt.add(56).cast::<u32>())
    } else {
        bytes.len() as u32
    };
    let chars = u32::from(ptr::read_unaligned(nt.add(22).cast::<u16>()));
    let name_bytes = name.as_bytes();
    let name_buf = malloc(name_bytes.len() + 1).cast::<u8>();
    if !name_buf.is_null() {
        ptr::copy_nonoverlapping(name_bytes.as_ptr(), name_buf, name_bytes.len());
        ptr::write_unaligned(name_buf.add(name_bytes.len()), 0);
    }
    let _ = opt_size;
    ptr::write_unaligned(
        loaded_image,
        LoadedImage {
            module_name: name_buf,
            h_file: usize::MAX as *mut c_void,
            mapped_address: buf,
            file_header: nt.cast_mut(),
            last_rva_section: sects.cast_mut(),
            number_of_sections: u32::from(num_sects),
            _pad0: 0,
            sections: sects.cast_mut(),
            characteristics: chars,
            f_system_image: 0,
            f_dos_image: 0,
            f_read_only: if read_only != 0 { 1 } else { 0 },
            version: 0,
            links_flink: ptr::null_mut(),
            links_blink: ptr::null_mut(),
            size_of_image,
            _pad1: 0,
        },
    );
    1
});

hcb12_abi_fn!(pub hle_unmap_and_load(loaded_image: *mut LoadedImage) -> i32 {
    if !is_valid_mut_ptr(loaded_image) {
        return 0;
    }
    let img = ptr::read_unaligned(loaded_image);
    if !img.mapped_address.is_null() {
        free(img.mapped_address.cast());
    }
    if !img.module_name.is_null() {
        free(img.module_name.cast());
    }
    ptr::write_bytes(loaded_image.cast::<u8>(), 0, std::mem::size_of::<LoadedImage>());
    1
});

// ============================================================================
// 4. `netapi32.dll`, `kernel32.dll`, `gdi32.dll`, `user32.dll`, `winmm.dll`
// ============================================================================

hcb12_abi_fn!(pub hle_net_share_enum(
    _server_name: *const u16,
    _level: u32,
    bufptr: *mut *mut u8,
    _prefmaxlen: u32,
    entriesread: *mut u32,
    totalentries: *mut u32,
    resume_handle: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(bufptr) {
        ptr::write_unaligned(bufptr, ptr::null_mut());
    }
    if is_valid_mut_ptr(entriesread) {
        ptr::write_unaligned(entriesread, 0);
    }
    if is_valid_mut_ptr(totalentries) {
        ptr::write_unaligned(totalentries, 0);
    }
    if is_valid_mut_ptr(resume_handle) {
        ptr::write_unaligned(resume_handle, 0);
    }
    // Privacy-safe offline sandbox reports zero network shares.
    ERROR_SUCCESS
});

hcb12_abi_fn!(pub hle_is_bad_write_ptr(lp: *mut c_void, ucb: usize) -> i32 {
    if ucb == 0 {
        return 0;
    }
    if !is_valid_mut_ptr(lp) {
        return 1;
    }
    if (lp as usize).checked_add(ucb).is_none() {
        return 1;
    }
    0
});

hcb12_abi_fn!(pub hle_get_currency_format_w(
    _locale: u32,
    _flags: u32,
    value: *const u16,
    _format: *const c_void,
    currency_str: *mut u16,
    cch_currency: i32,
) -> i32 {
    let raw = read_wstr_bounded(value, 128).unwrap_or_else(|| "0".to_owned());
    let num: f64 = raw.trim().parse().unwrap_or(0.0);
    let formatted = if num < 0.0 {
        format!("(${:.2})", -num)
    } else {
        format!("${:.2}", num)
    };
    let wide: Vec<u16> = formatted.encode_utf16().chain(std::iter::once(0)).collect();
    if cch_currency == 0 {
        return wide.len() as i32;
    }
    if !is_valid_mut_ptr(currency_str) || cch_currency < wide.len() as i32 {
        return 0;
    }
    ptr::copy_nonoverlapping(wide.as_ptr(), currency_str, wide.len());
    wide.len() as i32
});

hcb12_abi_fn!(pub hle_set_dib_color_table(
    hdc: *mut c_void,
    start: u32,
    entries: u32,
    prgbq: *const u32,
) -> u32 {
    if hdc.is_null() || entries == 0 || !is_valid_ptr(prgbq) {
        return 0;
    }
    let _ = start;
    entries.min(256)
});

hcb12_abi_fn!(pub hle_char_next_ex_a(
    code_page: u16,
    lp_current_char: *const u8,
    _flags: u32,
) -> *mut u8 {
    if !is_valid_ptr(lp_current_char) {
        return lp_current_char.cast_mut();
    }
    let b = ptr::read_unaligned(lp_current_char);
    if b == 0 {
        return lp_current_char.cast_mut();
    }
    let is_dbcs = matches!(code_page, 932 | 936 | 949 | 950) && b >= 0x81;
    if is_dbcs && ptr::read_unaligned(lp_current_char.add(1)) != 0 {
        lp_current_char.add(2).cast_mut()
    } else {
        lp_current_char.add(1).cast_mut()
    }
});

hcb12_abi_fn!(pub hle_get_class_long_ptr_a(_hwnd: *mut c_void, _index: i32) -> isize {
    0
});

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

hcb12_abi_fn!(pub hle_subtract_rect(
    dst: *mut WinRect,
    src1: *const WinRect,
    src2: *const WinRect,
) -> i32 {
    if !is_valid_mut_ptr(dst) || !is_valid_ptr(src1) || !is_valid_ptr(src2) {
        return 0;
    }
    let a = ptr::read_unaligned(src1);
    let b = ptr::read_unaligned(src2);
    if a.left >= a.right || a.top >= a.bottom {
        ptr::write_unaligned(
            dst,
            WinRect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
        );
        return 0;
    }
    // Check overlap.
    let il = a.left.max(b.left);
    let it = a.top.max(b.top);
    let ir = a.right.min(b.right);
    let ib = a.bottom.min(b.bottom);
    if il >= ir || it >= ib {
        ptr::write_unaligned(dst, a);
        return 1;
    }
    // Full cover -> empty rect.
    if il == a.left && ir == a.right && it == a.top && ib == a.bottom {
        ptr::write_unaligned(
            dst,
            WinRect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
        );
        return 0;
    }
    let mut out = a;
    if il == a.left && ir == a.right {
        if it == a.top {
            out.top = ib;
        } else if ib == a.bottom {
            out.bottom = it;
        }
    } else if it == a.top && ib == a.bottom {
        if il == a.left {
            out.left = ir;
        } else if ir == a.right {
            out.right = il;
        }
    }
    ptr::write_unaligned(dst, out);
    1
});

static NEXT_MM_TIMER_ID: AtomicU32 = AtomicU32::new(1);
static ACTIVE_MM_TIMERS: OnceLock<Mutex<HashSet<u32>>> = OnceLock::new();

fn mm_timers() -> &'static Mutex<HashSet<u32>> {
    ACTIVE_MM_TIMERS.get_or_init(|| Mutex::new(HashSet::new()))
}

hcb12_abi_fn!(pub hle_time_set_event(
    delay: u32,
    _resolution: u32,
    callback: *const c_void,
    _user: usize,
    _event_type: u32,
) -> u32 {
    if delay == 0 || callback.is_null() {
        return 0;
    }
    let id = NEXT_MM_TIMER_ID.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut set) = mm_timers().lock() {
        set.insert(id);
    }
    id
});

hcb12_abi_fn!(pub hle_time_kill_event(timer_id: u32) -> u32 {
    if let Ok(mut set) = mm_timers().lock() {
        if set.remove(&timer_id) {
            return TIMERR_NOERROR;
        }
    }
    TIMERR_NOCANDO
});

// ============================================================================
// 5. `ole32.dll`, `oleaut32.dll` ordinals, and `mfplat.dll`
// ============================================================================

hcb12_abi_fn!(pub hle_stg_create_docfile(
    _name: *const u16,
    _grf_mode: u32,
    _reserved: u32,
    ppstg_open: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppstg_open) {
        ptr::write_unaligned(ppstg_open, ptr::null_mut());
    }
    E_NOTIMPL
});

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VariantRaw {
    pub vt: u16,
    pub res1: u16,
    pub res2: u16,
    pub res3: u16,
    pub data: [u64; 2],
}

const VT_EMPTY: u16 = 0;
const VT_I2: u16 = 2;
const VT_I4: u16 = 3;
const VT_R4: u16 = 4;
const VT_R8: u16 = 5;
const VT_BSTR: u16 = 8;
const VT_BOOL: u16 = 11;
const VT_UI1: u16 = 17;
const VT_UI2: u16 = 18;
const VT_UI4: u16 = 19;
const VT_I8: u16 = 20;
const VT_UI8: u16 = 21;

hcb12_abi_fn!(pub hle_variant_change_type(
    pvarg_dest: *mut VariantRaw,
    pvar_src: *const VariantRaw,
    _w_flags: u16,
    vt: u16,
) -> i32 {
    if !is_valid_mut_ptr(pvarg_dest) || !is_valid_ptr(pvar_src) {
        return E_POINTER;
    }
    let src = ptr::read_unaligned(pvar_src);
    if src.vt == vt {
        ptr::write_unaligned(pvarg_dest, src);
        return S_OK;
    }
    let as_f64 = match src.vt {
        VT_EMPTY => 0.0,
        VT_I2 => f64::from(src.data[0] as i16),
        VT_I4 => f64::from(src.data[0] as i32),
        VT_R4 => f64::from(f32::from_bits(src.data[0] as u32)),
        VT_R8 => f64::from_bits(src.data[0]),
        VT_BOOL => {
            if (src.data[0] as i16) != 0 {
                -1.0
            } else {
                0.0
            }
        }
        VT_UI1 => f64::from(src.data[0] as u8),
        VT_UI2 => f64::from(src.data[0] as u16),
        VT_UI4 => f64::from(src.data[0] as u32),
        VT_I8 => (src.data[0] as i64) as f64,
        VT_UI8 => src.data[0] as f64,
        _ => return E_NOTIMPL,
    };
    let mut dst = VariantRaw {
        vt,
        res1: 0,
        res2: 0,
        res3: 0,
        data: [0; 2],
    };
    match vt {
        VT_EMPTY => {}
        VT_I2 => dst.data[0] = (as_f64 as i16) as u16 as u64,
        VT_I4 => dst.data[0] = (as_f64 as i32) as u32 as u64,
        VT_R4 => dst.data[0] = u64::from((as_f64 as f32).to_bits()),
        VT_R8 => dst.data[0] = as_f64.to_bits(),
        VT_BOOL => dst.data[0] = if as_f64 != 0.0 { 0xFFFF } else { 0 },
        VT_UI1 => dst.data[0] = u64::from(as_f64 as u8),
        VT_UI2 => dst.data[0] = u64::from(as_f64 as u16),
        VT_UI4 => dst.data[0] = u64::from(as_f64 as u32),
        VT_I8 => dst.data[0] = (as_f64 as i64) as u64,
        VT_UI8 => dst.data[0] = as_f64 as u64,
        VT_BSTR => return E_NOTIMPL,
        _ => return E_NOTIMPL,
    }
    ptr::write_unaligned(pvarg_dest, dst);
    S_OK
});

// Minimal static singleton `ICreateErrorInfo` vtable.
hcb12_abi_fn!(pub hle_ei_qi(this: *mut c_void, _riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, this);
    S_OK
});
hcb12_abi_fn!(pub hle_ei_addref(_this: *mut c_void) -> u32 { 1 });
hcb12_abi_fn!(pub hle_ei_release(_this: *mut c_void) -> u32 { 1 });
hcb12_abi_fn!(pub hle_ei_ok_noop(_this: *mut c_void, _arg: *const c_void) -> i32 { S_OK });

#[repr(transparent)]
struct SyncEiVtable([*const (); 8]);
unsafe impl Sync for SyncEiVtable {}

static CREATE_ERROR_INFO_VTABLE: SyncEiVtable = SyncEiVtable([
    hle_ei_qi as *const (),
    hle_ei_addref as *const (),
    hle_ei_release as *const (),
    hle_ei_ok_noop as *const (), // SetGUID
    hle_ei_ok_noop as *const (), // SetSource
    hle_ei_ok_noop as *const (), // SetDescription
    hle_ei_ok_noop as *const (), // SetHelpFile
    hle_ei_ok_noop as *const (), // SetHelpContext
]);

#[repr(C)]
struct CreateErrorInfoObj {
    vtbl: *const *const (),
}
unsafe impl Sync for CreateErrorInfoObj {}

static CREATE_ERROR_INFO_OBJ: CreateErrorInfoObj = CreateErrorInfoObj {
    vtbl: CREATE_ERROR_INFO_VTABLE.0.as_ptr(),
};

hcb12_abi_fn!(pub hle_create_error_info(pperrinfo: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pperrinfo) {
        return E_POINTER;
    }
    ptr::write_unaligned(
        pperrinfo,
        ptr::addr_of!(CREATE_ERROR_INFO_OBJ).cast_mut().cast(),
    );
    S_OK
});

hcb12_abi_fn!(pub hle_ole_create_property_frame(
    _hwnd_owner: *mut c_void,
    _x: u32,
    _y: u32,
    _caption: *const u16,
    _c_objects: u32,
    _pp_unk: *mut *mut c_void,
    _c_pages: u32,
    _p_page_clsid: *const Guid,
    _lcid: u32,
    _reserved: u32,
    _pv_reserved: *mut c_void,
) -> i32 {
    E_NOTIMPL
});

hcb12_abi_fn!(pub hle_mf_frame_rate_to_avg_time_per_frame(
    numerator: u32,
    denominator: u32,
    avg_time_per_frame: *mut u64,
) -> i32 {
    if !is_valid_mut_ptr(avg_time_per_frame) {
        return E_POINTER;
    }
    if numerator == 0 {
        ptr::write_unaligned(avg_time_per_frame, 0);
        return ERROR_INVALID_PARAMETER as i32 | (0x8007_0000u32 as i32);
    }
    let val = (10_000_000u128 * u128::from(denominator) + u128::from(numerator) / 2)
        / u128::from(numerator);
    ptr::write_unaligned(avg_time_per_frame, val.min(u128::from(u64::MAX)) as u64);
    S_OK
});

// ============================================================================
// 6. `msvcp140.dll` (iostreams, locale, call_once, exception_ptr, math)
// ============================================================================

static WCOUT_VTABLE: [AtomicUsize; 16] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static BASIC_IOS_W_VTABLE: [AtomicUsize; 4] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static BASIC_IOS_D_VTABLE: [AtomicUsize; 4] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static IOS_BASE_VTABLE: [AtomicUsize; 4] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static WCOUT_VBTABLE: [i32; 2] = [0, 0x10];
static WCOUT_OBJ: [AtomicUsize; 24] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static LOCIMP_OBJ: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static FACET_VTBL: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static MSVCP_INIT: OnceLock<()> = OnceLock::new();

hcb12_abi_fn!(pub hle_noop_dtor(this: *mut c_void, _flags: u32) -> *mut c_void { this });
hcb12_abi_fn!(pub hle_noop_incref(_this: *mut c_void) {});
hcb12_abi_fn!(pub hle_noop_decref(_this: *mut c_void) -> *mut c_void { ptr::null_mut() });
hcb12_abi_fn!(pub hle_noop_void(_this: *mut c_void) {});

hcb12_abi_fn!(pub hle_wcout_overflow(_this: *mut c_void, ch: u16) -> u16 {
    if let Some(c) = char::from_u32(u32::from(ch)) {
        print!("{c}");
    }
    ch
});

hcb12_abi_fn!(pub hle_wcout_xsputn(_this: *mut c_void, ptr_w: *const u16, count: i64) -> i64 {
    if !is_valid_ptr(ptr_w) || count <= 0 {
        return 0;
    }
    let slice = std::slice::from_raw_parts(ptr_w, count as usize);
    print!("{}", String::from_utf16_lossy(slice));
    count
});

hcb12_abi_fn!(pub hle_wcout_sync(_this: *mut c_void) -> i32 {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    0
});

fn ensure_msvcp_singletons() {
    MSVCP_INIT.get_or_init(|| {
        let dtor = hle_noop_dtor as *const () as usize;
        let inc = hle_noop_incref as *const () as usize;
        let dec = hle_noop_decref as *const () as usize;
        for slot in &BASIC_IOS_W_VTABLE {
            slot.store(dtor, Ordering::Release);
        }
        for slot in &BASIC_IOS_D_VTABLE {
            slot.store(dtor, Ordering::Release);
        }
        for slot in &IOS_BASE_VTABLE {
            slot.store(dtor, Ordering::Release);
        }
        FACET_VTBL[0].store(dtor, Ordering::Release);
        FACET_VTBL[1].store(inc, Ordering::Release);
        FACET_VTBL[2].store(dec, Ordering::Release);
        for slot in &FACET_VTBL[3..] {
            slot.store(dec, Ordering::Release);
        }
        LOCIMP_OBJ[0].store(FACET_VTBL.as_ptr() as usize, Ordering::Release);
        LOCIMP_OBJ[1].store(1, Ordering::Release);

        WCOUT_VTABLE[0].store(dtor, Ordering::Release);
        WCOUT_VTABLE[1].store(hle_noop_void as *const () as usize, Ordering::Release);
        WCOUT_VTABLE[2].store(hle_noop_void as *const () as usize, Ordering::Release);
        WCOUT_VTABLE[3].store(hle_wcout_overflow as *const () as usize, Ordering::Release);
        WCOUT_VTABLE[5].store(hle_wcout_xsputn as *const () as usize, Ordering::Release);
        WCOUT_VTABLE[13].store(hle_wcout_sync as *const () as usize, Ordering::Release);

        // WCOUT_OBJ[0] = vbtable, WCOUT_OBJ[2..] = basic_ios<wchar_t> at +0x10.
        // Place dummy streambuf pointer at WCOUT_OBJ[18] (offset 0x90) and point basic_ios::_Mystrbuf (+0x48 from +0x10 = +0x58 = index 11) to it.
        WCOUT_OBJ[0].store(WCOUT_VBTABLE.as_ptr() as usize, Ordering::Release);
        WCOUT_OBJ[2].store(BASIC_IOS_W_VTABLE.as_ptr() as usize, Ordering::Release);
        let sb_addr = ptr::addr_of!(WCOUT_OBJ[18]) as usize;
        WCOUT_OBJ[18].store(WCOUT_VTABLE.as_ptr() as usize, Ordering::Release);
        WCOUT_OBJ[11].store(sb_addr, Ordering::Release);
    });
}

hcb12_abi_fn!(pub hle_wostream_op_shl_u64(this: *mut c_void, val: u64) -> *mut c_void {
    if let Some(ios) = resolve_ios_vbase(this) {
        if ios_good(ios) {
            let fmt = ptr::read_unaligned(ios.add(IOS_FMTFL_OFFSET).cast::<i32>());
            let s = match fmt & IOS_BASEFIELD {
                IOS_HEX => format!("{val:x}"),
                IOS_OCT => format!("{val:o}"),
                _ => format!("{val}"),
            };
            let sb = ios_rdbuf(ios);
            for u in s.encode_utf16() {
                if call_wsb_sputc(sb, u) == 0xFFFF {
                    ios_setstate(ios, IOS_BADBIT);
                    break;
                }
            }
        }
    }
    this
});

hcb12_abi_fn!(pub hle_wostream_op_shl_i32(this: *mut c_void, val: i32) -> *mut c_void {
    if let Some(ios) = resolve_ios_vbase(this) {
        if ios_good(ios) {
            let fmt = ptr::read_unaligned(ios.add(IOS_FMTFL_OFFSET).cast::<i32>());
            let s = match fmt & IOS_BASEFIELD {
                IOS_HEX => format!("{:x}", val as u32),
                IOS_OCT => format!("{:o}", val as u32),
                _ => format!("{val}"),
            };
            let sb = ios_rdbuf(ios);
            for u in s.encode_utf16() {
                if call_wsb_sputc(sb, u) == 0xFFFF {
                    ios_setstate(ios, IOS_BADBIT);
                    break;
                }
            }
        }
    }
    this
});

hcb12_abi_fn!(pub hle_codecvt_w_d_ctor(this: *mut c_void, _refs: usize) -> *mut c_void {
    ensure_msvcp_singletons();
    if is_valid_mut_ptr(this) {
        ptr::write_unaligned(this.cast::<usize>(), FACET_VTBL.as_ptr() as usize);
        ptr::write_unaligned(this.cast::<usize>().add(1), 1usize);
    }
    this
});

hcb12_abi_fn!(pub hle_codecvt_w_d_dtor(_this: *mut c_void) {});

hcb12_abi_fn!(pub hle_locimp_addfac(_loc: *mut c_void, _fac: *mut c_void, _id: usize) {});

hcb12_abi_fn!(pub hle_new_locimp(_src: *const c_void) -> *mut c_void {
    ensure_msvcp_singletons();
    LOCIMP_OBJ.as_ptr().cast_mut().cast()
});

static CALL_ONCE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

hcb12_abi_fn!(pub hle_execute_once(
    flag: *mut usize,
    func: *const c_void,
    pv: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(flag) || func.is_null() {
        return 0;
    }
    // Fast path: already completed (MSVC `once_flag::_Opaque` == 1 or high bit).
    if ptr::read_unaligned(flag) != 0 {
        return 1;
    }
    let _g = CALL_ONCE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if ptr::read_unaligned(flag) != 0 {
        return 1;
    }
    #[cfg(target_arch = "x86_64")]
    let cb: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32 =
        std::mem::transmute(func);
    #[cfg(not(target_arch = "x86_64"))]
    let cb: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> i32 =
        std::mem::transmute(func);
    let ok = cb(ptr::null_mut(), pv, context);
    if ok != 0 {
        ptr::write_unaligned(flag, 1);
    }
    ok
});

hcb12_abi_fn!(pub hle_throw_future_error(_ec: *const c_void) {
    eprintln!("[al-hle] std::_Throw_future_error invoked");
});

hcb12_abi_fn!(pub hle_wiostream_ctor(
    this: *mut c_void,
    sb: *mut c_void,
    init_ios: i32,
) -> *mut c_void {
    if init_ios != 0 {
        if let Some(ios) = resolve_ios_vbase(this) {
            ensure_msvcp_singletons();
            ptr::write_unaligned(ios.cast::<usize>(), BASIC_IOS_W_VTABLE.as_ptr() as usize);
            ptr::write_unaligned(ios.add(IOS_STATE_OFFSET).cast::<i32>(), if sb.is_null() { IOS_BADBIT } else { 0 });
            ptr::write_unaligned(ios.add(IOS_FMTFL_OFFSET).cast::<i32>(), IOS_SKIPWS | IOS_DEC);
            ptr::write_unaligned(ios.add(IOS_RDBUF_OFFSET).cast::<*mut c_void>(), sb);
        }
    }
    if is_valid_mut_ptr(this) {
        ptr::write_unaligned(this.cast::<u8>().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(), 0);
    }
    this
});

hcb12_abi_fn!(pub hle_wiostream_dtor(_this: *mut c_void) {});

hcb12_abi_fn!(pub hle_istream_op_shr_bool(this: *mut c_void, out: *mut u8) -> *mut c_void {
    if let Some(ios) = resolve_ios_vbase(this) {
        if ios_good(ios) && is_valid_mut_ptr(out) {
            let sb = ios_rdbuf(ios);
            let fmt = ptr::read_unaligned(ios.add(IOS_FMTFL_OFFSET).cast::<i32>());
            if (fmt & IOS_SKIPWS) != 0 {
                loop {
                    let c = call_sb_sgetc(sb);
                    if c < 0 {
                        ios_setstate(ios, IOS_EOFBIT | IOS_FAILBIT);
                        return this;
                    }
                    if !(c as u8).is_ascii_whitespace() {
                        break;
                    }
                    let _ = call_sb_sbumpc(sb);
                }
            }
            if (fmt & IOS_BOOLALPHA) != 0 {
                let mut word = String::new();
                for _ in 0..5 {
                    let c = call_sb_sgetc(sb);
                    if c < 0 || !(c as u8).is_ascii_alphabetic() {
                        break;
                    }
                    word.push(call_sb_sbumpc(sb) as u8 as char);
                }
                match word.as_str() {
                    "true" => ptr::write_unaligned(out, 1),
                    "false" => ptr::write_unaligned(out, 0),
                    _ => ios_setstate(ios, IOS_FAILBIT),
                }
            } else {
                let c = call_sb_sgetc(sb);
                if c == i32::from(b'0') {
                    let _ = call_sb_sbumpc(sb);
                    ptr::write_unaligned(out, 0);
                } else if c == i32::from(b'1') {
                    let _ = call_sb_sbumpc(sb);
                    ptr::write_unaligned(out, 1);
                } else if c < 0 {
                    ios_setstate(ios, IOS_EOFBIT | IOS_FAILBIT);
                } else {
                    ios_setstate(ios, IOS_FAILBIT);
                }
            }
        }
    }
    this
});

hcb12_abi_fn!(pub hle_istream_op_shr_manip(
    this: *mut c_void,
    manip: *const c_void,
) -> *mut c_void {
    if !manip.is_null() {
        if let Some(ios) = resolve_ios_vbase(this) {
            #[cfg(target_arch = "x86_64")]
            let f: unsafe extern "win64" fn(*mut u8) -> *mut u8 = std::mem::transmute(manip);
            #[cfg(not(target_arch = "x86_64"))]
            let f: unsafe extern "C" fn(*mut u8) -> *mut u8 = std::mem::transmute(manip);
            let _ = f(ios);
        }
    }
    this
});

hcb12_abi_fn!(pub hle_ostream_op_shl_long(this: *mut c_void, val: i32) -> *mut c_void {
    if let Some(ios) = resolve_ios_vbase(this) {
        if ios_good(ios) {
            let fmt = ptr::read_unaligned(ios.add(IOS_FMTFL_OFFSET).cast::<i32>());
            let s = match fmt & IOS_BASEFIELD {
                IOS_HEX => format!("{:x}", val as u32),
                IOS_OCT => format!("{:o}", val as u32),
                _ => format!("{val}"),
            };
            let sb = ios_rdbuf(ios);
            let n = call_sb_sputn(sb, s.as_ptr(), s.len() as i64);
            if n != s.len() as i64 {
                ios_setstate(ios, IOS_BADBIT);
            }
        }
    }
    this
});

hcb12_abi_fn!(pub hle_ostream_op_shl_ulong(this: *mut c_void, val: u32) -> *mut c_void {
    if let Some(ios) = resolve_ios_vbase(this) {
        if ios_good(ios) {
            let fmt = ptr::read_unaligned(ios.add(IOS_FMTFL_OFFSET).cast::<i32>());
            let s = match fmt & IOS_BASEFIELD {
                IOS_HEX => format!("{val:x}"),
                IOS_OCT => format!("{val:o}"),
                _ => format!("{val}"),
            };
            let sb = ios_rdbuf(ios);
            let n = call_sb_sputn(sb, s.as_ptr(), s.len() as i64);
            if n != s.len() as i64 {
                ios_setstate(ios, IOS_BADBIT);
            }
        }
    }
    this
});

// MSVC `std::exception_ptr` is a 16-byte struct `{ void* _Data1; void* _Data2; }`.
hcb12_abi_fn!(pub hle_exception_ptr_create(ptr_out: *mut [usize; 2]) {
    if is_valid_mut_ptr(ptr_out) {
        ptr::write_unaligned(ptr_out, [0, 0]);
    }
});

hcb12_abi_fn!(pub hle_exception_ptr_destroy(ptr_in: *mut [usize; 2]) {
    if is_valid_mut_ptr(ptr_in) {
        ptr::write_unaligned(ptr_in, [0, 0]);
    }
});

hcb12_abi_fn!(pub hle_exception_ptr_copy(dst: *mut [usize; 2], src: *const [usize; 2]) {
    if is_valid_mut_ptr(dst) {
        let v = if is_valid_ptr(src) {
            ptr::read_unaligned(src)
        } else {
            [0, 0]
        };
        ptr::write_unaligned(dst, v);
    }
});

hcb12_abi_fn!(pub hle_exception_ptr_assign(dst: *mut [usize; 2], src: *const [usize; 2]) {
    hle_exception_ptr_copy(dst, src);
});

hcb12_abi_fn!(pub hle_exception_ptr_copy_exception(
    dst: *mut [usize; 2],
    exc: *const c_void,
    throw_info: *const c_void,
) {
    if is_valid_mut_ptr(dst) {
        ptr::write_unaligned(dst, [exc as usize, throw_info as usize]);
    }
});

hcb12_abi_fn!(pub hle_exception_ptr_current(dst: *mut [usize; 2]) {
    if is_valid_mut_ptr(dst) {
        ptr::write_unaligned(dst, [0, 0]);
    }
});

hcb12_abi_fn!(pub hle_exception_ptr_to_bool(src: *const [usize; 2]) -> u8 {
    if !is_valid_ptr(src) {
        return 0;
    }
    let v = ptr::read_unaligned(src);
    u8::from(v[0] != 0 || v[1] != 0)
});

hcb12_abi_fn!(pub hle_exception_ptr_rethrow(_src: *const [usize; 2]) {
    eprintln!("[al-hle] __ExceptionPtrRethrow invoked");
});

hcb12_abi_fn!(pub hle_ios_base_dtor_static(_this: *mut c_void) {});

hcb12_abi_fn!(pub hle_wstreambuf_pninc(this: *mut c_void) -> *mut u16 {
    if !is_valid_mut_ptr(this) {
        return ptr::null_mut();
    }
    let base = this.cast::<u8>();
    let pptr_slot = ptr::read_unaligned(base.add(0x40).cast::<*mut *mut u16>());
    let pcount_slot = ptr::read_unaligned(base.add(0x58).cast::<*mut i32>());
    if is_valid_mut_ptr(pptr_slot) && is_valid_mut_ptr(pcount_slot) {
        let p = ptr::read_unaligned(pptr_slot);
        let c = ptr::read_unaligned(pcount_slot);
        if is_valid_mut_ptr(p) {
            ptr::write_unaligned(pptr_slot, p.add(1));
            ptr::write_unaligned(pcount_slot, c.saturating_sub(1));
            return p;
        }
    }
    ptr::null_mut()
});

hcb12_abi_fn!(pub hle_streambuf_pubsetbuf(
    this: *mut c_void,
    buf: *mut u8,
    count: i64,
) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return ptr::null_mut();
    }
    let vtbl = ptr::read_unaligned(this.cast::<*const usize>());
    if is_valid_ptr(vtbl) {
        // MSVC `basic_streambuf<char>::setbuf` is vtable slot 11.
        let setbuf_addr = ptr::read_unaligned(vtbl.add(11));
        if setbuf_addr != 0 {
            #[cfg(target_arch = "x86_64")]
            let setbuf: unsafe extern "win64" fn(*mut c_void, *mut u8, i64) -> *mut c_void =
                std::mem::transmute(setbuf_addr);
            #[cfg(not(target_arch = "x86_64"))]
            let setbuf: unsafe extern "C" fn(*mut c_void, *mut u8, i64) -> *mut c_void =
                std::mem::transmute(setbuf_addr);
            return setbuf(this, buf, count);
        }
    }
    this
});

hcb12_abi_fn!(pub hle_ostream_seekp_off(
    this: *mut c_void,
    off: i64,
    way: i32,
) -> *mut c_void {
    if let Some(ios) = resolve_ios_vbase(this) {
        let sb = ios_rdbuf(ios);
        if is_valid_mut_ptr(sb) {
            let vtbl = ptr::read_unaligned(sb.cast::<*const usize>());
            if is_valid_ptr(vtbl) {
                // MSVC `basic_streambuf<char>::seekoff` is vtable slot 9.
                let seekoff_addr = ptr::read_unaligned(vtbl.add(9));
                if seekoff_addr != 0 {
                    let mut out_pos = [0i64; 3];
                    #[cfg(target_arch = "x86_64")]
                    let seekoff: unsafe extern "win64" fn(
                        *mut c_void,
                        *mut [i64; 3],
                        i64,
                        i32,
                        i32,
                    ) -> *mut [i64; 3] = std::mem::transmute(seekoff_addr);
                    #[cfg(not(target_arch = "x86_64"))]
                    let seekoff: unsafe extern "C" fn(
                        *mut c_void,
                        *mut [i64; 3],
                        i64,
                        i32,
                        i32,
                    ) -> *mut [i64; 3] = std::mem::transmute(seekoff_addr);
                    let _ = seekoff(sb, &mut out_pos, off, way, 2 /* out */);
                }
            }
        }
    }
    this
});

// MSVC `_Dtest(double *px)`: returns 0 (finite), -1 (inf), 1 (NaN), -2 (denorm), 2 (zero).
hcb12_abi_fn!(pub hle_dtest(px: *const f64) -> i16 {
    if !is_valid_ptr(px) {
        return 0;
    }
    let v = ptr::read_unaligned(px);
    if v.is_nan() {
        1
    } else if v.is_infinite() {
        -1
    } else if v == 0.0 {
        2
    } else if v.is_subnormal() {
        -2
    } else {
        0
    }
});

// MSVC `_Exp(double *px, double y, short eoff)`: computes `*px = y * exp(*px) * 2^eoff`.
hcb12_abi_fn!(pub hle_exp_scaled(px: *mut f64, y: f64, eoff: i16) -> i16 {
    if !is_valid_mut_ptr(px) {
        return 0;
    }
    let x = ptr::read_unaligned(px);
    let scale = 2.0_f64.powi(i32::from(eoff));
    let res = y * x.exp() * scale;
    ptr::write_unaligned(px, res);
    if res.is_nan() {
        1
    } else if res.is_infinite() {
        -1
    } else if res == 0.0 {
        2
    } else {
        0
    }
});

// ============================================================================
// 7. `concrt140.dll` (MSVC Concurrency Runtime, synchronous deterministic execution)
// ============================================================================

static PPL_PARALLEL_FOR_GUID: Guid = Guid {
    data1: 0x0518_E293,
    data2: 0x3D6A,
    data3: 0x4C1E,
    data4: [0x9D, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01],
};

#[repr(C)]
struct ConcrtSchedulerObj {
    tag: usize,
}
static DEFAULT_SCHEDULER: ConcrtSchedulerObj = ConcrtSchedulerObj { tag: 1 };

hcb12_abi_fn!(pub hle_cancel_beacon_ctor(this: *mut u32) -> *mut u32 {
    if is_valid_mut_ptr(this) {
        ptr::write_unaligned(this, 0);
    }
    this
});

hcb12_abi_fn!(pub hle_cancel_beacon_dtor(_this: *mut c_void) {});

hcb12_abi_fn!(pub hle_cancel_beacon_confirm(this: *const u32) -> u8 {
    if !is_valid_ptr(this) {
        return 0;
    }
    u8::from(ptr::read_unaligned(this) != 0)
});

hcb12_abi_fn!(pub hle_scheduler_policy_ctor(this: *mut usize) -> *mut usize {
    if is_valid_mut_ptr(this) {
        ptr::write_unaligned(this, 0);
    }
    this
});

hcb12_abi_fn!(pub hle_scheduler_policy_dtor(_this: *mut c_void) {});

hcb12_abi_fn!(pub hle_structured_task_dtor(_this: *mut c_void) {});

hcb12_abi_fn!(pub hle_chore_check_collection(_this: *mut c_void) {});

hcb12_abi_fn!(pub hle_context_current(out: *mut usize) -> *mut usize {
    if is_valid_mut_ptr(out) {
        ptr::write_unaligned(out, 1);
    }
    out
});

hcb12_abi_fn!(pub hle_get_num_vprocs() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1)
        .max(1)
});

hcb12_abi_fn!(pub hle_context_is_sync_blocked(_this: *const c_void) -> u8 {
    0
});

unsafe fn invoke_unrealized_chore(chore: *mut c_void) {
    if !is_valid_mut_ptr(chore) {
        return;
    }
    // `_UnrealizedChore::_M_pFunction` sits at offset +8 on MSVC x64.
    let fn_ptr = ptr::read_unaligned(chore.cast::<u8>().add(8).cast::<usize>());
    if fn_ptr != 0 {
        #[cfg(target_arch = "x86_64")]
        let f: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(fn_ptr);
        #[cfg(not(target_arch = "x86_64"))]
        let f: unsafe extern "C" fn(*mut c_void) = std::mem::transmute(fn_ptr);
        f(chore);
    }
}

hcb12_abi_fn!(pub hle_stc_run_and_wait(_this: *mut c_void, chore: *mut c_void) -> i32 {
    invoke_unrealized_chore(chore);
    // `Concurrency::completed == 1`
    1
});

hcb12_abi_fn!(pub hle_stc_schedule(_this: *mut c_void, chore: *mut c_void) {
    invoke_unrealized_chore(chore);
});

hcb12_abi_fn!(pub hle_spin_once(_this: *mut c_void) -> u8 {
    std::thread::yield_now();
    1
});

hcb12_abi_fn!(pub hle_trace_ppl(_guid: *const Guid, _level: u8, _event_type: i32) {});

hcb12_abi_fn!(pub hle_underlying_yield() {
    std::thread::yield_now();
});

hcb12_abi_fn!(pub hle_scheduler_create(_policy: *const c_void) -> *mut c_void {
    ptr::addr_of!(DEFAULT_SCHEDULER).cast_mut().cast()
});

hcb12_abi_fn!(pub hle_scheduler_detach() {});

hcb12_abi_fn!(pub hle_concrt_free(p: *mut c_void) {
    if !p.is_null() {
        free(p);
    }
});

hcb12_abi_fn!(pub hle_scheduler_get() -> *mut c_void {
    ptr::addr_of!(DEFAULT_SCHEDULER).cast_mut().cast()
});

hcb12_abi_fn!(pub hle_scheduler_id() -> u32 {
    1
});

hcb12_abi_fn!(pub hle_vproc_id() -> u32 {
    0
});

// ============================================================================
// 8. Export classification and lookup tables
// ============================================================================

/// Classifies `human_cpp_batch12` exports for `win64_os_ext::classify_win64_os_symbol`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    let canonical = canonical_module_name(canonical_dll);
    lookup_export(&canonical, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves `human_cpp_batch12` exports for `win64_os_ext::lookup_win64_os_export`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match (canonical.as_str(), sym_name) {
        // CRT (`ucrtbase.dll` / `msvcrt.dll`)
        (UCRTBASE_DLL | MSVCRT_DLL, "_dupenv_s") => hle_dupenv_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_recalloc") => hle_recalloc as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wsopen_dispatch") => {
            hle_wsopen_dispatch as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_wgetdcwd") => hle_wgetdcwd as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_wgetenv_s") => hle_wgetenv_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_get_tzname") => hle_get_tzname as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "set_terminate") => hle_set_terminate as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_tempnam") => hle_tempnam as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "ldiv") => hle_ldiv as *const () as usize,

        // `d3d12.dll` ordinals
        (D3D12_DLL, "#101") => hle_d3d12_ord101_create_device as *const () as usize,
        (D3D12_DLL, "#102") => hle_d3d12_ord102_get_debug_interface as *const () as usize,

        // `imagehlp.dll`
        (IMAGEHLP_DLL, "ImageDirectoryEntryToData") => {
            hle_image_directory_entry_to_data as *const () as usize
        }
        (IMAGEHLP_DLL, "ImageRvaToVa") => hle_image_rva_to_va as *const () as usize,
        (IMAGEHLP_DLL, "MapAndLoad") => hle_map_and_load as *const () as usize,
        (IMAGEHLP_DLL, "UnMapAndLoad") => hle_unmap_and_load as *const () as usize,

        // `netapi32.dll`, `kernel32.dll`, `gdi32.dll`, `user32.dll`, `winmm.dll`
        (NETAPI32_DLL, "NetShareEnum") => hle_net_share_enum as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "IsBadWritePtr") => hle_is_bad_write_ptr as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCurrencyFormatW") => {
            hle_get_currency_format_w as *const () as usize
        }
        (GDI32_DLL, "SetDIBColorTable") => hle_set_dib_color_table as *const () as usize,
        (USER32_DLL, "CharNextExA") => hle_char_next_ex_a as *const () as usize,
        (USER32_DLL, "GetClassLongPtrA") => hle_get_class_long_ptr_a as *const () as usize,
        (USER32_DLL, "SubtractRect") => hle_subtract_rect as *const () as usize,
        (WINMM_DLL, "timeSetEvent") => hle_time_set_event as *const () as usize,
        (WINMM_DLL, "timeKillEvent") => hle_time_kill_event as *const () as usize,

        // `ws2_32.dll`, `shlwapi.dll`, `ole32.dll`, `oleaut32.dll`, `mfplat.dll`
        (WS2_32_DLL | WSOCK32_DLL, "#101") => {
            return super::cli_batch5_ext::lookup_export(WS2_32_DLL, "WSAAsyncSelect");
        }
        (SHLWAPI_DLL, "#219") => {
            return super::godot_batch5::lookup_export(SHLWAPI_DLL, "QISearch");
        }
        (OLE32_DLL, "StgCreateDocfile") => hle_stg_create_docfile as *const () as usize,
        (OLEAUT32_DLL, "#12") => hle_variant_change_type as *const () as usize,
        (OLEAUT32_DLL, "#200") => {
            return super::bgfx_wgpu_100::lookup_export(OLEAUT32_DLL, "GetErrorInfo");
        }
        (OLEAUT32_DLL, "#201") => {
            return super::bgfx_wgpu_100::lookup_export(OLEAUT32_DLL, "SetErrorInfo");
        }
        (OLEAUT32_DLL, "#202") => hle_create_error_info as *const () as usize,
        (OLEAUT32_DLL, "#417") => hle_ole_create_property_frame as *const () as usize,
        (MFPLAT_DLL, "MFFrameRateToAverageTimePerFrame") => {
            hle_mf_frame_rate_to_avg_time_per_frame as *const () as usize
        }

        // `msvcp140.dll`
        (
            MSVCP140_DLL,
            "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@_K@Z",
        ) => hle_wostream_op_shl_u64 as *const () as usize,
        (
            MSVCP140_DLL,
            "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@H@Z",
        ) => hle_wostream_op_shl_i32 as *const () as usize,
        (
            MSVCP140_DLL,
            "?wcout@std@@3V?$basic_ostream@_WU?$char_traits@_W@std@@@1@A",
        ) => {
            ensure_msvcp_singletons();
            WCOUT_OBJ.as_ptr() as usize
        }
        (MSVCP140_DLL, "??0?$codecvt@_WDU_Mbstatet@@@std@@QEAA@_K@Z") => {
            hle_codecvt_w_d_ctor as *const () as usize
        }
        (MSVCP140_DLL, "??1?$codecvt@_WDU_Mbstatet@@@std@@MEAA@XZ") => {
            hle_codecvt_w_d_dtor as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?_Locimp_Addfac@_Locimp@locale@std@@CAXPEAV123@PEAVfacet@23@_K@Z",
        ) => hle_locimp_addfac as *const () as usize,
        (
            MSVCP140_DLL,
            "?_New_Locimp@_Locimp@locale@std@@CAPEAV123@AEBV123@@Z",
        ) => hle_new_locimp as *const () as usize,
        (
            MSVCP140_DLL,
            "?_Execute_once@std@@YAHAEAUonce_flag@1@P6AHPEAX1PEAPEAX@Z1@Z",
        ) => hle_execute_once as *const () as usize,
        (MSVCP140_DLL, "?_Throw_future_error@std@@YAXAEBVerror_code@1@@Z") => {
            hle_throw_future_error as *const () as usize
        }
        (
            MSVCP140_DLL,
            "??0?$basic_iostream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@@Z",
        ) => hle_wiostream_ctor as *const () as usize,
        (
            MSVCP140_DLL,
            "??1?$basic_iostream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
        ) => hle_wiostream_dtor as *const () as usize,
        (
            MSVCP140_DLL,
            "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_N@Z",
        ) => hle_istream_op_shr_bool as *const () as usize,
        (
            MSVCP140_DLL,
            "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAVios_base@1@AEAV21@@Z@Z",
        ) => hle_istream_op_shr_manip as *const () as usize,
        (
            MSVCP140_DLL,
            "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@J@Z",
        ) => hle_ostream_op_shl_long as *const () as usize,
        (
            MSVCP140_DLL,
            "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@K@Z",
        ) => hle_ostream_op_shl_ulong as *const () as usize,
        (MSVCP140_DLL, "??_7?$basic_ios@_WU?$char_traits@_W@std@@@std@@6B@") => {
            ensure_msvcp_singletons();
            BASIC_IOS_W_VTABLE.as_ptr() as usize
        }
        (MSVCP140_DLL, "??_7?$basic_ios@DU?$char_traits@D@std@@@std@@6B@") => {
            ensure_msvcp_singletons();
            BASIC_IOS_D_VTABLE.as_ptr() as usize
        }
        (MSVCP140_DLL, "??_7ios_base@std@@6B@") => {
            ensure_msvcp_singletons();
            IOS_BASE_VTABLE.as_ptr() as usize
        }
        (MSVCP140_DLL, "?__ExceptionPtrAssign@@YAXPEAXPEBX@Z") => {
            hle_exception_ptr_assign as *const () as usize
        }
        (MSVCP140_DLL, "?__ExceptionPtrCopy@@YAXPEAXPEBX@Z") => {
            hle_exception_ptr_copy as *const () as usize
        }
        (MSVCP140_DLL, "?__ExceptionPtrCopyException@@YAXPEAXPEBX1@Z") => {
            hle_exception_ptr_copy_exception as *const () as usize
        }
        (MSVCP140_DLL, "?__ExceptionPtrCreate@@YAXPEAX@Z") => {
            hle_exception_ptr_create as *const () as usize
        }
        (MSVCP140_DLL, "?__ExceptionPtrCurrentException@@YAXPEAX@Z") => {
            hle_exception_ptr_current as *const () as usize
        }
        (MSVCP140_DLL, "?__ExceptionPtrDestroy@@YAXPEAX@Z") => {
            hle_exception_ptr_destroy as *const () as usize
        }
        (MSVCP140_DLL, "?__ExceptionPtrRethrow@@YAXPEBX@Z") => {
            hle_exception_ptr_rethrow as *const () as usize
        }
        (MSVCP140_DLL, "?__ExceptionPtrToBool@@YA_NPEBX@Z") => {
            hle_exception_ptr_to_bool as *const () as usize
        }
        (MSVCP140_DLL, "?_Ios_base_dtor@ios_base@std@@CAXPEAV12@@Z") => {
            hle_ios_base_dtor_static as *const () as usize
        }
        (
            MSVCP140_DLL,
            "?_Pninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ",
        ) => hle_wstreambuf_pninc as *const () as usize,
        (
            MSVCP140_DLL,
            "?pubsetbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAPEAV12@PEAD_J@Z",
        ) => hle_streambuf_pubsetbuf as *const () as usize,
        (
            MSVCP140_DLL,
            "?seekp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
        ) => hle_ostream_seekp_off as *const () as usize,
        (MSVCP140_DLL, "_Dtest") => hle_dtest as *const () as usize,
        (MSVCP140_DLL, "_Exp") => hle_exp_scaled as *const () as usize,

        // `concrt140.dll`
        (CONCRT140_DLL, "??0_Cancellation_beacon@details@Concurrency@@QEAA@XZ") => {
            hle_cancel_beacon_ctor as *const () as usize
        }
        (CONCRT140_DLL, "??1_Cancellation_beacon@details@Concurrency@@QEAA@XZ") => {
            hle_cancel_beacon_dtor as *const () as usize
        }
        (
            CONCRT140_DLL,
            "?_Confirm_cancel@_Cancellation_beacon@details@Concurrency@@QEAA_NXZ",
        ) => hle_cancel_beacon_confirm as *const () as usize,
        (CONCRT140_DLL, "??0SchedulerPolicy@Concurrency@@QEAA@_KZZ") => {
            hle_scheduler_policy_ctor as *const () as usize
        }
        (CONCRT140_DLL, "??1SchedulerPolicy@Concurrency@@QEAA@XZ") => {
            hle_scheduler_policy_dtor as *const () as usize
        }
        (CONCRT140_DLL, "??1_StructuredTaskCollection@details@Concurrency@@QEAA@XZ") => {
            hle_structured_task_dtor as *const () as usize
        }
        (
            CONCRT140_DLL,
            "?_CheckTaskCollection@_UnrealizedChore@details@Concurrency@@IEAAXXZ",
        ) => hle_chore_check_collection as *const () as usize,
        (CONCRT140_DLL, "?_CurrentContext@_Context@details@Concurrency@@SA?AV123@XZ") => {
            hle_context_current as *const () as usize
        }
        (
            CONCRT140_DLL,
            "?_GetNumberOfVirtualProcessors@_CurrentScheduler@details@Concurrency@@SAIXZ",
        ) => hle_get_num_vprocs as *const () as usize,
        (
            CONCRT140_DLL,
            "?_IsSynchronouslyBlocked@_Context@details@Concurrency@@QEBA_NXZ",
        ) => hle_context_is_sync_blocked as *const () as usize,
        (
            CONCRT140_DLL,
            "?_RunAndWait@_StructuredTaskCollection@details@Concurrency@@QEAA?AW4_TaskCollectionStatus@23@PEAV_UnrealizedChore@23@@Z",
        ) => hle_stc_run_and_wait as *const () as usize,
        (
            CONCRT140_DLL,
            "?_Schedule@_StructuredTaskCollection@details@Concurrency@@QEAAXPEAV_UnrealizedChore@23@@Z",
        ) => hle_stc_schedule as *const () as usize,
        (CONCRT140_DLL, "?_SpinOnce@?$_SpinWait@$00@details@Concurrency@@QEAA_NXZ") => {
            hle_spin_once as *const () as usize
        }
        (
            CONCRT140_DLL,
            "?_Trace_ppl_function@Concurrency@@YAXAEBU_GUID@@EW4ConcRT_EventType@1@@Z",
        ) => hle_trace_ppl as *const () as usize,
        (CONCRT140_DLL, "?_UnderlyingYield@details@Concurrency@@YAXXZ") => {
            hle_underlying_yield as *const () as usize
        }
        (CONCRT140_DLL, "?_Yield@_Context@details@Concurrency@@SAXXZ") => {
            hle_underlying_yield as *const () as usize
        }
        (CONCRT140_DLL, "?Create@Scheduler@Concurrency@@SAPEAV12@AEBVSchedulerPolicy@2@@Z") => {
            hle_scheduler_create as *const () as usize
        }
        (CONCRT140_DLL, "?Detach@CurrentScheduler@Concurrency@@SAXXZ") => {
            hle_scheduler_detach as *const () as usize
        }
        (CONCRT140_DLL, "?Free@Concurrency@@YAXPEAX@Z") => hle_concrt_free as *const () as usize,
        (CONCRT140_DLL, "?Get@CurrentScheduler@Concurrency@@SAPEAVScheduler@2@XZ") => {
            hle_scheduler_get as *const () as usize
        }
        (CONCRT140_DLL, "?Id@CurrentScheduler@Concurrency@@SAIXZ") => {
            hle_scheduler_id as *const () as usize
        }
        (CONCRT140_DLL, "?PPLParallelForEventGuid@Concurrency@@3U_GUID@@B") => {
            ptr::addr_of!(PPL_PARALLEL_FOR_GUID) as usize
        }
        (CONCRT140_DLL, "?VirtualProcessorId@Context@Concurrency@@SAIXZ") => {
            hle_vproc_id as *const () as usize
        }

        _ => return None,
    };
    let _ = (ERROR_INVALID_PARAMETER, ERROR_INSUFFICIENT_BUFFER);
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::{classify_win64_os_symbol, lookup_win64_os_export};

    #[test]
    fn human_cpp_batch12_exports_classify_and_resolve() {
        let cases: &[(&str, &str)] = &[
            ("ucrtbase.dll", "_dupenv_s"),
            ("ucrtbase.dll", "_recalloc"),
            ("ucrtbase.dll", "_wsopen_dispatch"),
            ("ucrtbase.dll", "_wgetdcwd"),
            ("ucrtbase.dll", "_wgetenv_s"),
            ("ucrtbase.dll", "_get_tzname"),
            ("ucrtbase.dll", "set_terminate"),
            ("ucrtbase.dll", "_tempnam"),
            ("ucrtbase.dll", "ldiv"),
            ("d3d12.dll", "#101"),
            ("d3d12.dll", "#102"),
            ("imagehlp.dll", "ImageDirectoryEntryToData"),
            ("imagehlp.dll", "ImageRvaToVa"),
            ("imagehlp.dll", "MapAndLoad"),
            ("imagehlp.dll", "UnMapAndLoad"),
            ("netapi32.dll", "NetShareEnum"),
            ("kernel32.dll", "IsBadWritePtr"),
            ("kernel32.dll", "GetCurrencyFormatW"),
            ("gdi32.dll", "SetDIBColorTable"),
            ("user32.dll", "CharNextExA"),
            ("user32.dll", "GetClassLongPtrA"),
            ("user32.dll", "SubtractRect"),
            ("winmm.dll", "timeSetEvent"),
            ("winmm.dll", "timeKillEvent"),
            ("ws2_32.dll", "#101"),
            ("shlwapi.dll", "#219"),
            ("ole32.dll", "StgCreateDocfile"),
            ("oleaut32.dll", "#12"),
            ("oleaut32.dll", "#200"),
            ("oleaut32.dll", "#201"),
            ("oleaut32.dll", "#202"),
            ("oleaut32.dll", "#417"),
            ("mfplat.dll", "MFFrameRateToAverageTimePerFrame"),
            (
                "msvcp140.dll",
                "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@_K@Z",
            ),
            (
                "msvcp140.dll",
                "??6?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV01@H@Z",
            ),
            (
                "msvcp140.dll",
                "?wcout@std@@3V?$basic_ostream@_WU?$char_traits@_W@std@@@1@A",
            ),
            ("msvcp140.dll", "??0?$codecvt@_WDU_Mbstatet@@@std@@QEAA@_K@Z"),
            ("msvcp140.dll", "??1?$codecvt@_WDU_Mbstatet@@@std@@MEAA@XZ"),
            (
                "msvcp140.dll",
                "?_Locimp_Addfac@_Locimp@locale@std@@CAXPEAV123@PEAVfacet@23@_K@Z",
            ),
            (
                "msvcp140.dll",
                "?_New_Locimp@_Locimp@locale@std@@CAPEAV123@AEBV123@@Z",
            ),
            (
                "msvcp140.dll",
                "?_Execute_once@std@@YAHAEAUonce_flag@1@P6AHPEAX1PEAPEAX@Z1@Z",
            ),
            (
                "msvcp140.dll",
                "?_Throw_future_error@std@@YAXAEBVerror_code@1@@Z",
            ),
            (
                "msvcp140.dll",
                "??0?$basic_iostream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@@Z",
            ),
            (
                "msvcp140.dll",
                "??1?$basic_iostream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
            ),
            (
                "msvcp140.dll",
                "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEA_N@Z",
            ),
            (
                "msvcp140.dll",
                "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAVios_base@1@AEAV21@@Z@Z",
            ),
            (
                "msvcp140.dll",
                "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@J@Z",
            ),
            (
                "msvcp140.dll",
                "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@K@Z",
            ),
            (
                "msvcp140.dll",
                "??_7?$basic_ios@_WU?$char_traits@_W@std@@@std@@6B@",
            ),
            (
                "msvcp140.dll",
                "??_7?$basic_ios@DU?$char_traits@D@std@@@std@@6B@",
            ),
            ("msvcp140.dll", "??_7ios_base@std@@6B@"),
            ("msvcp140.dll", "?__ExceptionPtrAssign@@YAXPEAXPEBX@Z"),
            ("msvcp140.dll", "?__ExceptionPtrCopy@@YAXPEAXPEBX@Z"),
            (
                "msvcp140.dll",
                "?__ExceptionPtrCopyException@@YAXPEAXPEBX1@Z",
            ),
            ("msvcp140.dll", "?__ExceptionPtrCreate@@YAXPEAX@Z"),
            ("msvcp140.dll", "?__ExceptionPtrCurrentException@@YAXPEAX@Z"),
            ("msvcp140.dll", "?__ExceptionPtrDestroy@@YAXPEAX@Z"),
            ("msvcp140.dll", "?__ExceptionPtrRethrow@@YAXPEBX@Z"),
            ("msvcp140.dll", "?__ExceptionPtrToBool@@YA_NPEBX@Z"),
            ("msvcp140.dll", "?_Ios_base_dtor@ios_base@std@@CAXPEAV12@@Z"),
            (
                "msvcp140.dll",
                "?_Pninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ",
            ),
            (
                "msvcp140.dll",
                "?pubsetbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAPEAV12@PEAD_J@Z",
            ),
            (
                "msvcp140.dll",
                "?seekp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
            ),
            ("msvcp140.dll", "_Dtest"),
            ("msvcp140.dll", "_Exp"),
            (
                "concrt140.dll",
                "??0_Cancellation_beacon@details@Concurrency@@QEAA@XZ",
            ),
            (
                "concrt140.dll",
                "??1_Cancellation_beacon@details@Concurrency@@QEAA@XZ",
            ),
            (
                "concrt140.dll",
                "?_Confirm_cancel@_Cancellation_beacon@details@Concurrency@@QEAA_NXZ",
            ),
            ("concrt140.dll", "??0SchedulerPolicy@Concurrency@@QEAA@_KZZ"),
            ("concrt140.dll", "??1SchedulerPolicy@Concurrency@@QEAA@XZ"),
            (
                "concrt140.dll",
                "??1_StructuredTaskCollection@details@Concurrency@@QEAA@XZ",
            ),
            (
                "concrt140.dll",
                "?_CheckTaskCollection@_UnrealizedChore@details@Concurrency@@IEAAXXZ",
            ),
            (
                "concrt140.dll",
                "?_CurrentContext@_Context@details@Concurrency@@SA?AV123@XZ",
            ),
            (
                "concrt140.dll",
                "?_GetNumberOfVirtualProcessors@_CurrentScheduler@details@Concurrency@@SAIXZ",
            ),
            (
                "concrt140.dll",
                "?_IsSynchronouslyBlocked@_Context@details@Concurrency@@QEBA_NXZ",
            ),
            (
                "concrt140.dll",
                "?_RunAndWait@_StructuredTaskCollection@details@Concurrency@@QEAA?AW4_TaskCollectionStatus@23@PEAV_UnrealizedChore@23@@Z",
            ),
            (
                "concrt140.dll",
                "?_Schedule@_StructuredTaskCollection@details@Concurrency@@QEAAXPEAV_UnrealizedChore@23@@Z",
            ),
            (
                "concrt140.dll",
                "?_SpinOnce@?$_SpinWait@$00@details@Concurrency@@QEAA_NXZ",
            ),
            (
                "concrt140.dll",
                "?_Trace_ppl_function@Concurrency@@YAXAEBU_GUID@@EW4ConcRT_EventType@1@@Z",
            ),
            (
                "concrt140.dll",
                "?_UnderlyingYield@details@Concurrency@@YAXXZ",
            ),
            ("concrt140.dll", "?_Yield@_Context@details@Concurrency@@SAXXZ"),
            (
                "concrt140.dll",
                "?Create@Scheduler@Concurrency@@SAPEAV12@AEBVSchedulerPolicy@2@@Z",
            ),
            (
                "concrt140.dll",
                "?Detach@CurrentScheduler@Concurrency@@SAXXZ",
            ),
            ("concrt140.dll", "?Free@Concurrency@@YAXPEAX@Z"),
            (
                "concrt140.dll",
                "?Get@CurrentScheduler@Concurrency@@SAPEAVScheduler@2@XZ",
            ),
            ("concrt140.dll", "?Id@CurrentScheduler@Concurrency@@SAIXZ"),
            (
                "concrt140.dll",
                "?PPLParallelForEventGuid@Concurrency@@3U_GUID@@B",
            ),
            (
                "concrt140.dll",
                "?VirtualProcessorId@Context@Concurrency@@SAIXZ",
            ),
        ];
        assert_eq!(cases.len(), 88);
        for (dll, sym) in cases {
            assert_eq!(
                classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn human_cpp_batch12_crt_win32_and_math_contracts() {
        unsafe {
            assert_eq!(hle_ldiv(17, 5), LdivT { quot: 3, rem: 2 });
            assert_eq!(hle_ldiv(1, 0), LdivT { quot: 0, rem: 0 });

            let mut tz_len = 0usize;
            let mut tz_buf = [0u8; 8];
            assert_eq!(hle_get_tzname(&mut tz_len, tz_buf.as_mut_ptr(), 8, 0), 0);
            assert_eq!(tz_len, 4);
            assert_eq!(&tz_buf[..4], b"UTC\0");

            let p = hle_recalloc(ptr::null_mut(), 4, 8);
            assert!(!p.is_null());
            let slice = std::slice::from_raw_parts(p.cast::<u8>(), 32);
            assert!(slice.iter().all(|&b| b == 0));
            free(p);

            let tmp = hle_tempnam(c"D:\\tmp".as_ptr().cast(), c"cmp".as_ptr().cast());
            assert!(!tmp.is_null());
            let s = read_cstr_bounded(tmp, 128).unwrap();
            assert!(s.starts_with("D:\\tmp\\cmp_"));
            free(tmp.cast());

            let mut avg = 0u64;
            assert_eq!(
                hle_mf_frame_rate_to_avg_time_per_frame(60, 1, &mut avg),
                S_OK
            );
            assert_eq!(avg, 166_667);

            let mut out_r = WinRect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            let a = WinRect {
                left: 0,
                top: 0,
                right: 100,
                bottom: 100,
            };
            let b = WinRect {
                left: 0,
                top: 0,
                right: 100,
                bottom: 40,
            };
            assert_eq!(hle_subtract_rect(&mut out_r, &a, &b), 1);
            assert_eq!(
                out_r,
                WinRect {
                    left: 0,
                    top: 40,
                    right: 100,
                    bottom: 100
                }
            );

            let tid = hle_time_set_event(16, 1, 0x10000usize as *const c_void, 0, 1);
            assert_ne!(tid, 0);
            assert_eq!(hle_time_kill_event(tid), TIMERR_NOERROR);
            assert_eq!(hle_time_kill_event(tid), TIMERR_NOCANDO);

            let src_v = VariantRaw {
                vt: VT_I4,
                res1: 0,
                res2: 0,
                res3: 0,
                data: [42, 0],
            };
            let mut dst_v = VariantRaw {
                vt: VT_EMPTY,
                res1: 0,
                res2: 0,
                res3: 0,
                data: [0, 0],
            };
            assert_eq!(hle_variant_change_type(&mut dst_v, &src_v, 0, VT_R8), S_OK);
            assert_eq!(f64::from_bits(dst_v.data[0]), 42.0);

            let mut x = 0.0f64;
            assert_eq!(hle_dtest(&x), 2);
            x = f64::NAN;
            assert_eq!(hle_dtest(&x), 1);
            x = f64::INFINITY;
            assert_eq!(hle_dtest(&x), -1);
            x = 0.0;
            assert_eq!(hle_exp_scaled(&mut x, 3.0, 2), 0);
            assert!((x - 12.0).abs() < 1e-12);
        }
    }

    #[test]
    fn human_cpp_batch12_pe_helpers_call_once_and_concrt() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        hcb12_abi_fn!(pub once_cb(_f: *mut c_void, _pv: *mut c_void, _ctx: *mut *mut c_void) -> i32 {
            CALLS.fetch_add(1, Ordering::Relaxed);
            1
        });
        hcb12_abi_fn!(pub chore_fn(chore: *mut c_void) {
            unsafe {
                let p = chore.cast::<usize>().add(2);
                ptr::write_unaligned(p, 0xCAFE);
            }
        });
        unsafe {
            let mut flag = 0usize;
            assert_eq!(
                hle_execute_once(
                    &mut flag,
                    once_cb as *const c_void,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                1
            );
            assert_eq!(
                hle_execute_once(
                    &mut flag,
                    once_cb as *const c_void,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                1
            );
            assert_eq!(CALLS.load(Ordering::Relaxed), 1);

            let mut chore = [0usize, chore_fn as *const () as usize, 0usize];
            assert_eq!(
                hle_stc_run_and_wait(ptr::null_mut(), chore.as_mut_ptr().cast()),
                1
            );
            assert_eq!(chore[2], 0xCAFE);

            let mut exc = [0usize; 2];
            hle_exception_ptr_create(&mut exc);
            assert_eq!(hle_exception_ptr_to_bool(&exc), 0);
            hle_exception_ptr_copy_exception(&mut exc, 0x20000 as *const c_void, ptr::null());
            assert_eq!(hle_exception_ptr_to_bool(&exc), 1);
            hle_exception_ptr_destroy(&mut exc);
            assert_eq!(hle_exception_ptr_to_bool(&exc), 0);

            assert_eq!(
                hle_d3d12_ord101_create_device(ptr::null_mut(), 0, ptr::null(), ptr::null_mut()),
                S_FALSE
            );
            assert_eq!(
                hle_net_share_enum(
                    ptr::null(),
                    1,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                ERROR_SUCCESS
            );

            // Synthetic minimal PE32+ buffer for ImageDirectoryEntryToData / ImageRvaToVa.
            let mut pe = vec![0u8; 0x300];
            pe[0] = b'M';
            pe[1] = b'Z';
            pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
            pe[0x80..0x84].copy_from_slice(&0x0000_4550u32.to_le_bytes());
            pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // 1 section
            pe[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes()); // OptionalHeader64 size
            pe[0x98..0x9A].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
            pe[0x98 + 108..0x98 + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
                                                                              // Export dir entry 0 -> RVA 0x1020, size 0x40
            pe[0x98 + 112..0x98 + 116].copy_from_slice(&0x1020u32.to_le_bytes());
            pe[0x98 + 116..0x98 + 120].copy_from_slice(&0x40u32.to_le_bytes());
            // Section header at 0x98 + 0xF0 = 0x188: VA=0x1000, VSize=0x100, RawSize=0x100, RawPtr=0x200
            pe[0x190..0x194].copy_from_slice(&0x100u32.to_le_bytes());
            pe[0x194..0x198].copy_from_slice(&0x1000u32.to_le_bytes());
            pe[0x198..0x19C].copy_from_slice(&0x100u32.to_le_bytes());
            pe[0x19C..0x1A0].copy_from_slice(&0x200u32.to_le_bytes());
            let mut sz = 0u32;
            let p = hle_image_directory_entry_to_data(pe.as_ptr(), 0, 0, &mut sz);
            assert_eq!(sz, 0x40);
            assert_eq!(p as usize - pe.as_ptr() as usize, 0x220);
        }
    }
}
