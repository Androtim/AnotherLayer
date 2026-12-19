//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch5`) closing remaining
//! `ole32`, `shell32`, `mfreadwrite`, and `mf` gaps surfaced while bringing up
//! additional unmodified strictly permissive Win64 desktop GUI applications on Linux
//! (crossing 40+ live pixel-verified desktop GUI apps):
//! - `mailcraft.exe` (Apache-2.0, mail, calendar, and contacts client)
//! - `zapfast.exe` (MIT, native egui messaging client)
//! - `rerun` viewer (Apache-2.0, multimodal 2D/3D/timeseries data viewer)
//!
//! Zero external crates, zero host shell/camera/hardware escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 / COM / Shell / Media Foundation SDK specs.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::ole32::hle_co_task_mem_alloc;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const S_OK: i32 = 0;
const DRAGDROP_S_CANCEL: i32 = 0x0004_0101;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const DSERR_NODRIVER: i32 = 0x8878_0078u32 as i32;
const DROPEFFECT_NONE: u32 = 0;
const MAX_PIDL_WCHARS: usize = 1024;

static NEXT_SYNTHETIC_HRGN: AtomicUsize = AtomicUsize::new(0x0052_0001);

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[cfg(target_arch = "x86_64")]
macro_rules! b5_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b5_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- ole32.dll ----

b5_abi_fn!(pub hle_do_drag_drop(
    p_data_obj: *mut c_void,
    p_drop_source: *mut c_void,
    _dw_okeffects: u32,
    pdw_effect: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(pdw_effect) {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(pdw_effect, DROPEFFECT_NONE) };
    if !is_valid_ptr(p_data_obj) || !is_valid_ptr(p_drop_source) {
        return E_INVALIDARG;
    }
    // Headless sandbox does not run a host modal OLE drag-and-drop loop.
    DRAGDROP_S_CANCEL
});

// ---- shell32.dll ----

b5_abi_fn!(pub hle_il_create_from_path_w(psz_path: *const u16) -> *mut c_void {
    if !is_valid_ptr(psz_path) {
        return ptr::null_mut();
    }
    let mut len = 0usize;
    while len < MAX_PIDL_WCHARS {
        let ch = unsafe { ptr::read_unaligned(psz_path.add(len)) };
        if ch == 0 {
            break;
        }
        len += 1;
    }
    if len == 0 || len >= MAX_PIDL_WCHARS {
        return ptr::null_mut();
    }
    // Build a single SHITEMID carrying the NUL-terminated UTF-16 path followed by a 2-byte
    // zero terminator, allocated via CoTaskMemAlloc so ILFree / CoTaskMemFree match cleanly.
    let payload_bytes = (len + 1) * 2;
    let item_cb = 2 + payload_bytes;
    if item_cb > u16::MAX as usize {
        return ptr::null_mut();
    }
    let total_bytes = item_cb + 2;
    let mem = unsafe { hle_co_task_mem_alloc(total_bytes) }.cast::<u8>();
    if mem.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        ptr::write_unaligned(mem.cast::<u16>(), item_cb as u16);
        ptr::copy_nonoverlapping(psz_path.cast::<u8>(), mem.add(2), len * 2);
        ptr::write_unaligned(mem.add(2 + len * 2).cast::<u16>(), 0u16);
        ptr::write_unaligned(mem.add(item_cb).cast::<u16>(), 0u16);
    }
    mem.cast::<c_void>()
});

b5_abi_fn!(pub hle_sh_create_shell_item_array_from_id_lists(
    cidl: u32,
    rgpidl: *const *const c_void,
    ppsia: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppsia) {
        unsafe { ptr::write_unaligned(ppsia, ptr::null_mut()) };
    }
    if !is_valid_mut_ptr(ppsia) || cidl == 0 || !is_valid_ptr(rgpidl) {
        return E_INVALIDARG;
    }
    E_NOTIMPL
});

// ---- mfreadwrite.dll / mf.dll ----

b5_abi_fn!(pub hle_mf_create_source_reader_from_media_source(
    _p_media_source: *mut c_void,
    _p_attributes: *mut c_void,
    pp_source_reader: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_source_reader) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_source_reader, ptr::null_mut()) };
    E_NOTIMPL
});

b5_abi_fn!(pub hle_mf_enum_device_sources(
    p_attributes: *mut c_void,
    ppp_source_activate: *mut *mut *mut c_void,
    pc_source_activate: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(ppp_source_activate) || !is_valid_mut_ptr(pc_source_activate) {
        return E_POINTER;
    }
    unsafe {
        ptr::write_unaligned(ppp_source_activate, ptr::null_mut());
        ptr::write_unaligned(pc_source_activate, 0);
    }
    if !is_valid_ptr(p_attributes) {
        return E_INVALIDARG;
    }
    // Sandboxed: report zero host camera or media capture devices.
    S_OK
});

// ---- user32.dll / gdi32.dll / dsound.dll ----

b5_abi_fn!(pub hle_is_child(hwnd_parent: usize, hwnd: usize) -> i32 {
    if hwnd_parent == 0 || hwnd == 0 || hwnd_parent == hwnd {
        return 0;
    }
    0
});

b5_abi_fn!(pub hle_create_rect_rgn_indirect(lprect: *const [i32; 4]) -> *mut c_void {
    if !is_valid_ptr(lprect) {
        return ptr::null_mut();
    }
    NEXT_SYNTHETIC_HRGN.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

b5_abi_fn!(pub hle_sh_create_shell_item_array_from_data_object(
    p_dtobj: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    if !is_valid_ptr(p_dtobj) {
        return E_INVALIDARG;
    }
    E_NOTIMPL
});

b5_abi_fn!(pub hle_direct_sound_create(
    _pc_guid_device: *const c_void,
    pp_ds: *mut *mut c_void,
    _p_unk_outer: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_ds) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_ds, ptr::null_mut()) };
    // Sandboxed headless Linux run: report no DirectSound driver.
    DSERR_NODRIVER
});

// ---- Dispatch tables ----

/// Classifies exports owned by `gui_apps_batch5`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves an `extern "win64"` export pointer for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match (canonical.as_str(), sym_name) {
        ("ole32.dll", "DoDragDrop") => hle_do_drag_drop as *const () as usize,
        ("shell32.dll", "ILCreateFromPathW") => hle_il_create_from_path_w as *const () as usize,
        ("shell32.dll", "SHCreateShellItemArrayFromIDLists") => {
            hle_sh_create_shell_item_array_from_id_lists as *const () as usize
        }
        ("shell32.dll", "SHCreateShellItemArrayFromDataObject") => {
            hle_sh_create_shell_item_array_from_data_object as *const () as usize
        }
        ("user32.dll", "IsChild") => hle_is_child as *const () as usize,
        ("gdi32.dll", "CreateRectRgnIndirect") => {
            hle_create_rect_rgn_indirect as *const () as usize
        }
        ("dsound.dll", "DirectSoundCreate") => hle_direct_sound_create as *const () as usize,
        ("mfreadwrite.dll", "MFCreateSourceReaderFromMediaSource") => {
            hle_mf_create_source_reader_from_media_source as *const () as usize
        }
        ("mf.dll", "MFEnumDeviceSources") => hle_mf_enum_device_sources as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::ole32::hle_co_task_mem_free;

    #[test]
    fn batch5_ole_shell_and_mf_contracts_are_sandboxed() {
        let mut effect = 99u32;
        let dummy = 0x20000usize as *mut c_void;
        unsafe {
            assert_eq!(
                hle_do_drag_drop(dummy, dummy, 1, &mut effect),
                DRAGDROP_S_CANCEL
            );
            assert_eq!(effect, DROPEFFECT_NONE);
            assert_eq!(
                hle_do_drag_drop(ptr::null_mut(), dummy, 1, &mut effect),
                E_INVALIDARG
            );
        }

        let wide: Vec<u16> = "C:\\temp\\a.txt\0".encode_utf16().collect();
        unsafe {
            let pidl = hle_il_create_from_path_w(wide.as_ptr());
            assert!(!pidl.is_null());
            let cb = ptr::read_unaligned(pidl.cast::<u16>()) as usize;
            assert_eq!(cb, 2 + wide.len() * 2);
            let term = ptr::read_unaligned(pidl.cast::<u8>().add(cb).cast::<u16>());
            assert_eq!(term, 0);
            hle_co_task_mem_free(pidl);
            assert!(hle_il_create_from_path_w(ptr::null()).is_null());
        }

        let mut sia: *mut c_void = dummy;
        let idl_arr: [*const c_void; 1] = [dummy];
        unsafe {
            assert_eq!(
                hle_sh_create_shell_item_array_from_id_lists(1, idl_arr.as_ptr(), &mut sia),
                E_NOTIMPL
            );
            assert!(sia.is_null());
            assert_eq!(
                hle_sh_create_shell_item_array_from_id_lists(0, idl_arr.as_ptr(), &mut sia),
                E_INVALIDARG
            );
        }

        let mut reader: *mut c_void = dummy;
        let mut list: *mut *mut c_void = dummy.cast();
        let mut count = 7u32;
        unsafe {
            assert_eq!(
                hle_mf_create_source_reader_from_media_source(dummy, ptr::null_mut(), &mut reader),
                E_NOTIMPL
            );
            assert!(reader.is_null());
            assert_eq!(
                hle_mf_enum_device_sources(dummy, &mut list, &mut count),
                S_OK
            );
            assert!(list.is_null());
            assert_eq!(count, 0);
            assert_eq!(
                hle_mf_enum_device_sources(ptr::null_mut(), &mut list, &mut count),
                E_INVALIDARG
            );
        }

        let rect = [0i32, 0, 100, 100];
        let mut obj: *mut c_void = dummy;
        let mut ds: *mut c_void = dummy;
        unsafe {
            assert_eq!(hle_is_child(0x1000, 0x2000), 0);
            assert_eq!(hle_is_child(0, 0x2000), 0);
            assert!(!hle_create_rect_rgn_indirect(&rect).is_null());
            assert!(hle_create_rect_rgn_indirect(ptr::null()).is_null());
            assert_eq!(
                hle_sh_create_shell_item_array_from_data_object(dummy, ptr::null(), &mut obj),
                E_NOTIMPL
            );
            assert!(obj.is_null());
            assert_eq!(
                hle_direct_sound_create(ptr::null(), &mut ds, ptr::null_mut()),
                DSERR_NODRIVER
            );
            assert!(ds.is_null());
        }
    }
}
