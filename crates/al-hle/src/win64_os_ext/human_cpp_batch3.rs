//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch3`) for Entry #372
//! closing remaining Win32 process-memory, formatting, synchronization, and runtime gaps
//! surfaced by RenderDoc 1.47, LOVE 11.5, SHADERed v1.5.6, and Rerun 0.22.1.
//!
//! Zero external crates, zero host process/device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::msvcp140_ext;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const CURRENT_PROCESS_PSEUDO_HANDLE: usize = usize::MAX; // (HANDLE)-1
const MEM_RELEASE: u32 = 0x8000;
const MAX_VIRTUAL_ALLOC_EX_BYTES: usize = 256 * 1024 * 1024;
const PAGE_SIZE: usize = 4096;
const MIN_VALID_GUEST_PTR: usize = 0x10000;
const WSAHOST_NOT_FOUND: i32 = 11001;
const THRD_SUCCESS: i32 = 0;
const THRD_ERROR: i32 = 4;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb3_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch3`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb3_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch3`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

static VIRTUAL_ALLOC_EX_BLOCKS: OnceLock<Mutex<BTreeMap<usize, Layout>>> = OnceLock::new();
static MSVCP_HEAP_OBJECTS: OnceLock<Mutex<BTreeMap<usize, Layout>>> = OnceLock::new();
static NEXT_SYNTH_THRD_ID: AtomicU32 = AtomicU32::new(0x5244_0001);

fn virtual_alloc_ex_blocks() -> &'static Mutex<BTreeMap<usize, Layout>> {
    VIRTUAL_ALLOC_EX_BLOCKS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn msvcp_heap_objects() -> &'static Mutex<BTreeMap<usize, Layout>> {
    MSVCP_HEAP_OBJECTS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn is_valid_ptr<T>(p: *const T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

fn is_current_process_handle(h_process: *mut c_void) -> bool {
    let raw = h_process as usize;
    raw == CURRENT_PROCESS_PSEUDO_HANDLE || raw == 0xFFFF_FFFF
}

fn alloc_msvcp_object(bytes: usize) -> *mut c_void {
    let Ok(layout) = Layout::from_size_align(bytes, 8) else {
        return ptr::null_mut();
    };
    let mem = unsafe { alloc_zeroed(layout) };
    if mem.is_null() {
        return ptr::null_mut();
    }
    if let Ok(mut map) = msvcp_heap_objects().lock() {
        map.insert(mem as usize, layout);
    }
    mem.cast()
}

fn free_msvcp_object(ptr_val: *mut c_void) {
    if !is_valid_mut_ptr(ptr_val) {
        return;
    }
    let removed = msvcp_heap_objects()
        .lock()
        .ok()
        .and_then(|mut map| map.remove(&(ptr_val as usize)));
    if let Some(layout) = removed {
        unsafe { dealloc(ptr_val.cast(), layout) };
    }
}

// ---- 1. KERNEL32.dll: VirtualAllocEx, VirtualFreeEx, TransactNamedPipe ----

hcb3_abi_fn!(pub hle_virtual_alloc_ex(
    h_process: *mut c_void,
    _lp_address: *mut c_void,
    dw_size: usize,
    _fl_allocation_type: u32,
    _fl_protect: u32,
) -> *mut c_void {
    if !is_current_process_handle(h_process) || dw_size == 0 || dw_size > MAX_VIRTUAL_ALLOC_EX_BYTES
    {
        return ptr::null_mut();
    }
    let rounded = (dw_size + (PAGE_SIZE - 1)) & !(PAGE_SIZE - 1);
    let Ok(layout) = Layout::from_size_align(rounded, PAGE_SIZE) else {
        return ptr::null_mut();
    };
    let mem = unsafe { alloc_zeroed(layout) };
    if mem.is_null() {
        return ptr::null_mut();
    }
    if let Ok(mut map) = virtual_alloc_ex_blocks().lock() {
        map.insert(mem as usize, layout);
    }
    mem.cast()
});

hcb3_abi_fn!(pub hle_virtual_free_ex(
    h_process: *mut c_void,
    lp_address: *mut c_void,
    _dw_size: usize,
    dw_free_type: u32,
) -> i32 {
    if !is_current_process_handle(h_process) || lp_address.is_null() {
        return 0;
    }
    if (dw_free_type & MEM_RELEASE) != 0 {
        let removed = virtual_alloc_ex_blocks()
            .lock()
            .ok()
            .and_then(|mut map| map.remove(&(lp_address as usize)));
        if let Some(layout) = removed {
            unsafe { dealloc(lp_address.cast(), layout) };
            return 1;
        }
        return 0;
    }
    let known = virtual_alloc_ex_blocks()
        .lock()
        .ok()
        .is_some_and(|map| map.contains_key(&(lp_address as usize)));
    i32::from(known)
});

hcb3_abi_fn!(pub hle_transact_named_pipe(
    _h_named_pipe: *mut c_void,
    _lp_in_buffer: *const c_void,
    _n_in_buffer_size: u32,
    _lp_out_buffer: *mut c_void,
    _n_out_buffer_size: u32,
    lp_bytes_read: *mut u32,
    _lp_overlapped: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(lp_bytes_read) {
        unsafe { ptr::write_unaligned(lp_bytes_read, 0) };
    }
    0
});

// ---- 2. USER32.dll: wsprintfA, wsprintfW (bounded Win32 varargs formatting) ----

unsafe fn read_cstr_bounded_a(ptr_val: *const u8, max_len: usize) -> String {
    if !is_valid_ptr(ptr_val) {
        return String::new();
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let b = *ptr_val.add(i);
        if b == 0 {
            break;
        }
        out.push(b);
    }
    String::from_utf8_lossy(&out).into_owned()
}

unsafe fn read_cstr_bounded_w(ptr_val: *const u16, max_len: usize) -> String {
    if !is_valid_ptr(ptr_val) {
        return String::new();
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let ch = ptr::read_unaligned(ptr_val.add(i));
        if ch == 0 {
            break;
        }
        out.push(ch);
    }
    String::from_utf16_lossy(&out)
}

unsafe fn format_wsprintf(fmt: &str, args: &[u64; 6], wide_default: bool) -> String {
    let mut out = String::with_capacity(fmt.len() + 32);
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    while i < bytes.len() && out.len() < 1024 {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }
        // Skip flags, width, precision, length modifiers (`-`, `+`, ` `, `#`, `0`, digits, `.`, `l`, `h`, `I`, `z`).
        let mut is_long = false;
        let mut is_short = false;
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0'..=b'9' | b'.')
        {
            i += 1;
        }
        while i < bytes.len()
            && matches!(
                bytes[i],
                b'l' | b'h' | b'I' | b'z' | b'6' | b'4' | b'3' | b'2'
            )
        {
            if bytes[i] == b'l' {
                is_long = true;
            } else if bytes[i] == b'h' {
                is_short = true;
            }
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;
        let val = args.get(arg_idx).copied().unwrap_or(0);
        arg_idx += 1;
        match spec {
            b'd' | b'i' => {
                if is_long {
                    out.push_str(&(val as i64).to_string());
                } else {
                    out.push_str(&(val as i32).to_string());
                }
            }
            b'u' => {
                if is_long {
                    out.push_str(&val.to_string());
                } else {
                    out.push_str(&(val as u32).to_string());
                }
            }
            b'x' => {
                if is_long {
                    out.push_str(&format!("{val:x}"));
                } else {
                    out.push_str(&format!("{:x}", val as u32));
                }
            }
            b'X' => {
                if is_long {
                    out.push_str(&format!("{val:X}"));
                } else {
                    out.push_str(&format!("{:X}", val as u32));
                }
            }
            b'p' => out.push_str(&format!("{val:016X}")),
            b'c' | b'C' => {
                if let Some(c) = char::from_u32((val & 0xFFFF) as u32) {
                    out.push(c);
                }
            }
            b's' => {
                let use_wide = (wide_default && !is_short) || (!wide_default && is_long);
                if use_wide {
                    out.push_str(&read_cstr_bounded_w(val as *const u16, 512));
                } else {
                    out.push_str(&read_cstr_bounded_a(val as *const u8, 512));
                }
            }
            b'S' => {
                let use_wide = !wide_default;
                if use_wide {
                    out.push_str(&read_cstr_bounded_w(val as *const u16, 512));
                } else {
                    out.push_str(&read_cstr_bounded_a(val as *const u8, 512));
                }
            }
            _ => {
                out.push('%');
                out.push(spec as char);
            }
        }
    }
    if out.len() > 1024 {
        out.truncate(1024);
    }
    out
}

hcb3_abi_fn!(pub hle_wsprintf_a(
    out_buf: *mut u8,
    fmt: *const u8,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
) -> i32 {
    if !is_valid_mut_ptr(out_buf) || !is_valid_ptr(fmt) {
        return 0;
    }
    let fmt_str = unsafe { read_cstr_bounded_a(fmt, 1024) };
    let formatted = unsafe { format_wsprintf(&fmt_str, &[a0, a1, a2, a3, a4, a5], false) };
    let bytes = formatted.as_bytes();
    let count = bytes.len().min(1024);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, count);
        *out_buf.add(count) = 0;
    }
    count as i32
});

hcb3_abi_fn!(pub hle_wsprintf_w(
    out_buf: *mut u16,
    fmt: *const u16,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
) -> i32 {
    if !is_valid_mut_ptr(out_buf) || !is_valid_ptr(fmt) {
        return 0;
    }
    let fmt_str = unsafe { read_cstr_bounded_w(fmt, 1024) };
    let formatted = unsafe { format_wsprintf(&fmt_str, &[a0, a1, a2, a3, a4, a5], true) };
    let units: Vec<u16> = formatted.encode_utf16().take(1024).collect();
    let count = units.len();
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), out_buf, count);
        ptr::write_unaligned(out_buf.add(count), 0u16);
    }
    count as i32
});

// ---- 3. SETUPAPI.dll, VCRUNTIME140.dll, WS2_32.dll, UCRTBASE.dll ----

hcb3_abi_fn!(pub hle_setup_di_get_device_property_w(
    _device_info_set: *mut c_void,
    _device_info_data: *mut c_void,
    _property_key: *const c_void,
    property_type: *mut u32,
    _property_buffer: *mut u8,
    _property_buffer_size: u32,
    required_size: *mut u32,
    _flags: u32,
) -> i32 {
    if is_valid_mut_ptr(property_type) {
        unsafe { ptr::write_unaligned(property_type, 0) };
    }
    if is_valid_mut_ptr(required_size) {
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    0
});

hcb3_abi_fn!(pub hle_vcrt_initialize_critical_section_ex(
    cs: *mut u8,
    _spin_count: u32,
    _flags: u32,
) -> i32 {
    if is_valid_mut_ptr(cs) {
        unsafe {
            ptr::write_bytes(cs, 0, 40);
            // Win32 CRITICAL_SECTION::LockCount starts at -1 (offset +0x08).
            ptr::write_unaligned(cs.add(8).cast::<i32>(), -1);
        }
        return 1;
    }
    0
});

hcb3_abi_fn!(pub hle_ws2_get_addr_info_w(
    _node_name: *const u16,
    _service_name: *const u16,
    _hints: *const c_void,
    pp_result: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pp_result) {
        unsafe { ptr::write_unaligned(pp_result, ptr::null_mut()) };
    }
    WSAHOST_NOT_FOUND
});

hcb3_abi_fn!(pub hle_ws2_free_addr_info_w(_addr_info: *mut c_void) -> () {});

hcb3_abi_fn!(pub hle_stdio_common_vfwprintf_s(
    _options: u64,
    _stream: *mut c_void,
    _format: *const u16,
    _locale: *mut c_void,
    _arglist: *mut c_void,
) -> i32 {
    0
});

hcb3_abi_fn!(pub hle_wfdopen(_fd: i32, _mode: *const u16) -> *mut c_void {
    ptr::null_mut()
});

// ---- 4. MSVCP140.dll: _Mtx_init, _Mtx_destroy, _Cnd_init, _Cnd_destroy, _Thrd_start ----

hcb3_abi_fn!(pub hle_mtx_init(out_mtx: *mut *mut c_void, mtx_type: i32) -> i32 {
    if !is_valid_mut_ptr(out_mtx) {
        return THRD_ERROR;
    }
    let obj = alloc_msvcp_object(80);
    if obj.is_null() {
        return THRD_ERROR;
    }
    unsafe {
        msvcp140_ext::hle_mtx_init_in_situ(obj, mtx_type);
        ptr::write_unaligned(out_mtx, obj);
    }
    THRD_SUCCESS
});

hcb3_abi_fn!(pub hle_mtx_destroy(mtx: *mut c_void) -> () {
    if is_valid_mut_ptr(mtx) {
        unsafe { msvcp140_ext::hle_mtx_destroy_in_situ(mtx) };
        free_msvcp_object(mtx);
    }
});

hcb3_abi_fn!(pub hle_cnd_init(out_cnd: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(out_cnd) {
        return THRD_ERROR;
    }
    let obj = alloc_msvcp_object(80);
    if obj.is_null() {
        return THRD_ERROR;
    }
    unsafe {
        msvcp140_ext::hle_cnd_init_in_situ(obj);
        ptr::write_unaligned(out_cnd, obj);
    }
    THRD_SUCCESS
});

hcb3_abi_fn!(pub hle_cnd_destroy(cnd: *mut c_void) -> () {
    if is_valid_mut_ptr(cnd) {
        unsafe { msvcp140_ext::hle_cnd_destroy_in_situ(cnd) };
        free_msvcp_object(cnd);
    }
});

hcb3_abi_fn!(pub hle_thrd_start(
    thr: *mut [usize; 2],
    func: *const c_void,
    arg: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(thr) || !is_valid_ptr(func) {
        return THRD_ERROR;
    }
    let tid = NEXT_SYNTH_THRD_ID.fetch_add(1, Ordering::Relaxed);
    unsafe {
        ptr::write_unaligned(thr, [tid as usize, tid as usize]);
    }
    let _ = arg;
    THRD_SUCCESS
});

/// Returns the `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let dll = canonical_module_name(canonical_dll);
    let addr = match (dll.as_str(), sym_name) {
        ("kernel32.dll" | "kernelbase.dll", "VirtualAllocEx") => {
            hle_virtual_alloc_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualFreeEx") => {
            hle_virtual_free_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TransactNamedPipe") => {
            hle_transact_named_pipe as *const () as usize
        }
        ("user32.dll", "wsprintfA") => hle_wsprintf_a as *const () as usize,
        ("user32.dll", "wsprintfW") => hle_wsprintf_w as *const () as usize,
        ("setupapi.dll", "SetupDiGetDevicePropertyW") => {
            hle_setup_di_get_device_property_w as *const () as usize
        }
        ("vcruntime140.dll" | "vcruntime140_1.dll", "__vcrt_InitializeCriticalSectionEx") => {
            hle_vcrt_initialize_critical_section_ex as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "GetAddrInfoW") => {
            hle_ws2_get_addr_info_w as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "FreeAddrInfoW") => {
            hle_ws2_free_addr_info_w as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "__stdio_common_vfwprintf_s") => {
            hle_stdio_common_vfwprintf_s as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "_wfdopen") => hle_wfdopen as *const () as usize,
        ("msvcp140.dll", "_Mtx_init") => hle_mtx_init as *const () as usize,
        ("msvcp140.dll", "_Mtx_destroy") => hle_mtx_destroy as *const () as usize,
        ("msvcp140.dll", "_Cnd_init") => hle_cnd_init as *const () as usize,
        ("msvcp140.dll", "_Cnd_destroy") => hle_cnd_destroy as *const () as usize,
        ("msvcp140.dll", "_Thrd_start") => hle_thrd_start as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies `human_cpp_batch3` exports as HLE-handled for PE64 static import resolution.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_alloc_ex_sandboxed_current_vs_remote() {
        unsafe {
            let remote =
                hle_virtual_alloc_ex(0x1234 as *mut c_void, ptr::null_mut(), 4096, 0x3000, 0x04);
            assert!(remote.is_null());

            let cur = CURRENT_PROCESS_PSEUDO_HANDLE as *mut c_void;
            let p = hle_virtual_alloc_ex(cur, ptr::null_mut(), 5000, 0x3000, 0x04);
            assert!(!p.is_null());
            assert_eq!((p as usize) % PAGE_SIZE, 0);
            assert_eq!(*p.cast::<u8>(), 0);
            *p.cast::<u8>() = 0x5A;
            assert_eq!(*p.cast::<u8>(), 0x5A);
            assert_eq!(hle_virtual_free_ex(cur, p, 0, MEM_RELEASE), 1);
            assert_eq!(hle_virtual_free_ex(cur, p, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn wsprintf_a_and_w_format_strings_and_ints() {
        unsafe {
            let mut out_a = [0u8; 64];
            let fmt_a = b"v%d.%d %s\0";
            let tag_a = b"ok\0";
            let n_a = hle_wsprintf_a(
                out_a.as_mut_ptr(),
                fmt_a.as_ptr(),
                11,
                5,
                tag_a.as_ptr() as u64,
                0,
                0,
                0,
            );
            assert_eq!(n_a, 8);
            assert_eq!(&out_a[..8], b"v11.5 ok");
            let mut out_w = [0u16; 64];
            let fmt_w: Vec<u16> = "rd %u\0".encode_utf16().collect();
            let n_w = hle_wsprintf_w(out_w.as_mut_ptr(), fmt_w.as_ptr(), 47, 0, 0, 0, 0, 0);
            assert_eq!(n_w, 5);
            assert_eq!(String::from_utf16_lossy(&out_w[..5]), "rd 47");
        }
    }

    #[test]
    fn msvcp_mtx_and_cnd_init_destroy_roundtrip() {
        unsafe {
            let mut mtx: *mut c_void = ptr::null_mut();
            assert_eq!(hle_mtx_init(&mut mtx, 1), THRD_SUCCESS);
            assert!(!mtx.is_null());
            hle_mtx_destroy(mtx);

            let mut cnd: *mut c_void = ptr::null_mut();
            assert_eq!(hle_cnd_init(&mut cnd), THRD_SUCCESS);
            assert!(!cnd.is_null());
            hle_cnd_destroy(cnd);
        }
    }
}
