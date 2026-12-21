//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch13`) closing focused Win32,
//! Advapi32/EventLog, Kernel32 (INI/Wow64/Namespace/Volume), User32 (DPI/menu/scroll/caret),
//! Comctl32 ordinal `#380`, UCRT wide-find/errno, PDH, Crypt32, Cabinet, CldApi, SFC, and
//! WofUtil exports surfaced while bringing up unmodified strictly permissive Win64 desktop
//! GUI applications on Linux Wayland for Entry #351.
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr;

thread_local! {
    static B13_ERRNO: Cell<i32> = const { Cell::new(0) };
}

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_SERVICE_DISABLED: u32 = 1058;
const ERROR_INVALID_SID: u32 = 1337;

const S_OK: i32 = 0;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;

const ENOENT: i32 = 2;
const EINVAL: i32 = 22;

const PDH_NO_DATA: i32 = 0x8000_07D5u32 as i32;
const PDH_CSTATUS_NO_OBJECT: i32 = 0xC000_0BB8u32 as i32;
const PDH_INVALID_ARGUMENT: i32 = 0xC000_0BBDu32 as i32;

const SYNTHETIC_BOUNDARY_HANDLE: usize = 0x5C30_0001;
const SYNTHETIC_NAMESPACE_HANDLE: usize = 0x5C30_0002;
const SYNTHETIC_PDH_COUNTER_A: usize = 0x5C30_0010;

// Default dialog base units (average character width 8 px, height 16 px).
const DEFAULT_DIALOG_BASE_UNITS: i32 = (16 << 16) | 8;

#[inline]
fn set_last_error(code: u32) {
    super::default_os_ext()
        .godot_user32_batch6
        .set_last_error(code);
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

fn set_crt_errno(code: i32) {
    B13_ERRNO.with(|c| c.set(code));
    super::default_os_ext().cli_batch2_ext.set_errno(code);
}

#[cfg(target_arch = "x86_64")]
macro_rules! b13_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! b13_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the system ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- kernel32.dll ----

b13_abi_fn!(pub hle_get_private_profile_int_w(
    _app_name: *const u16,
    _key_name: *const u16,
    default_val: i32,
    _file_name: *const u16,
) -> u32 {
    set_last_error(ERROR_SUCCESS);
    default_val as u32
});

b13_abi_fn!(pub hle_get_system_wow64_directory_w(
    buffer: *mut u16,
    size: u32,
) -> u32 {
    const PATH: &str = "C:\\Windows\\SysWOW64";
    let units: Vec<u16> = PATH.encode_utf16().collect();
    let needed = units.len() as u32 + 1;
    if size == 0 || !is_valid_mut_ptr(buffer) {
        return needed;
    }
    if size < needed {
        return needed;
    }
    // SAFETY: Caller guarantees `buffer` holds at least `size >= needed` UTF-16 code units.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        ptr::write_unaligned(buffer.add(units.len()), 0);
    }
    set_last_error(ERROR_SUCCESS);
    units.len() as u32
});

b13_abi_fn!(pub hle_set_process_shutdown_parameters(
    _level: u32,
    _flags: u32,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

b13_abi_fn!(pub hle_delete_volume_mount_point_w(
    volume_mount_point: *const u16,
) -> i32 {
    if !is_valid_ptr(volume_mount_point) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

b13_abi_fn!(pub hle_set_volume_mount_point_w(
    volume_mount_point: *const u16,
    volume_name: *const u16,
) -> i32 {
    if !is_valid_ptr(volume_mount_point) || !is_valid_ptr(volume_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

b13_abi_fn!(pub hle_create_boundary_descriptor_w(
    name: *const u16,
    _flags: u32,
) -> *mut c_void {
    if !is_valid_ptr(name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    set_last_error(ERROR_SUCCESS);
    SYNTHETIC_BOUNDARY_HANDLE as *mut c_void
});

b13_abi_fn!(pub hle_add_sid_to_boundary_descriptor(
    boundary_descriptor: *mut *mut c_void,
    required_sid: *const c_void,
) -> i32 {
    if !is_valid_mut_ptr(boundary_descriptor) || !is_valid_ptr(required_sid) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

b13_abi_fn!(pub hle_create_private_namespace_w(
    _private_namespace_attributes: *mut c_void,
    boundary_descriptor: *mut c_void,
    alias_prefix: *const u16,
) -> *mut c_void {
    if boundary_descriptor.is_null() || !is_valid_ptr(alias_prefix) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    set_last_error(ERROR_SUCCESS);
    SYNTHETIC_NAMESPACE_HANDLE as *mut c_void
});

b13_abi_fn!(pub hle_open_private_namespace_w(
    boundary_descriptor: *mut c_void,
    alias_prefix: *const u16,
) -> *mut c_void {
    if boundary_descriptor.is_null() || !is_valid_ptr(alias_prefix) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    set_last_error(ERROR_SUCCESS);
    SYNTHETIC_NAMESPACE_HANDLE as *mut c_void
});

b13_abi_fn!(pub hle_delete_boundary_descriptor(
    _boundary_descriptor: *mut c_void,
) -> () {
});

// ---- advapi32.dll ----

b13_abi_fn!(pub hle_open_event_log_w(
    _unc_server_name: *const u16,
    _source_name: *const u16,
) -> *mut c_void {
    set_last_error(ERROR_ACCESS_DENIED);
    ptr::null_mut()
});

b13_abi_fn!(pub hle_read_event_log_w(
    _h_event_log: *mut c_void,
    _dw_read_flags: u32,
    _dw_record_offset: u32,
    _lp_buffer: *mut c_void,
    _n_number_of_bytes_to_read: u32,
    bytes_read: *mut u32,
    min_bytes_needed: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(bytes_read) {
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(bytes_read, 0) };
    }
    if is_valid_mut_ptr(min_bytes_needed) {
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(min_bytes_needed, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b13_abi_fn!(pub hle_close_event_log(_h_event_log: *mut c_void) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

b13_abi_fn!(pub hle_convert_sid_to_string_sid_a(
    sid: *const c_void,
    string_sid: *mut *mut u8,
) -> i32 {
    if !is_valid_mut_ptr(string_sid) || !is_valid_ptr(sid) {
        set_last_error(ERROR_INVALID_SID);
        return 0;
    }
    // SAFETY: Caller passes a valid Win32 SID header (8 bytes + 4 * SubAuthorityCount bytes).
    let (revision, sub_count, auth) = unsafe {
        let base = sid.cast::<u8>();
        let rev = ptr::read_unaligned(base);
        let cnt = ptr::read_unaligned(base.add(1)) as usize;
        if rev != 1 || cnt > 15 {
            set_last_error(ERROR_INVALID_SID);
            return 0;
        }
        let mut authority: u64 = 0;
        for i in 0..6 {
            authority = (authority << 8) | u64::from(ptr::read_unaligned(base.add(2 + i)));
        }
        (rev, cnt, authority)
    };
    let mut rendered = format!("S-{revision}-{auth}");
    for i in 0..sub_count {
        // SAFETY: Bounds checked above (`cnt <= 15` and caller provides valid SID).
        let sub = unsafe { ptr::read_unaligned(sid.cast::<u8>().add(8 + i * 4).cast::<u32>()) };
        rendered.push('-');
        rendered.push_str(&sub.to_string());
    }
    rendered.push('\0');
    let bytes = rendered.as_bytes();
    let dst = super::default_os_ext()
        .com
        .task_mem_alloc(bytes.len(), None)
        .cast::<u8>();
    if dst.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `dst` was just allocated with `bytes.len()` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        ptr::write_unaligned(string_sid, dst);
    }
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- user32.dll ----

b13_abi_fn!(pub hle_are_dpi_awareness_contexts_equal(
    dpi_context_a: usize,
    dpi_context_b: usize,
) -> i32 {
    if dpi_context_a == dpi_context_b {
        1
    } else {
        0
    }
});

b13_abi_fn!(pub hle_keybd_event(
    _b_vk: u8,
    _b_scan: u8,
    _dw_flags: u32,
    _dw_extra_info: usize,
) -> () {
    // Sandboxed: never inject synthetic host keyboard events.
});

b13_abi_fn!(pub hle_get_dialog_base_units() -> i32 {
    DEFAULT_DIALOG_BASE_UNITS
});

b13_abi_fn!(pub hle_get_menu_item_id(_h_menu: *mut c_void, _n_pos: i32) -> u32 {
    u32::MAX
});

b13_abi_fn!(pub hle_get_sub_menu(_h_menu: *mut c_void, _n_pos: i32) -> *mut c_void {
    ptr::null_mut()
});

b13_abi_fn!(pub hle_get_scroll_info(
    hwnd: *mut c_void,
    n_bar: i32,
    lpsi: *mut u8,
) -> i32 {
    if !is_valid_mut_ptr(lpsi) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller passed a validated guest SCROLLINFO pointer.
    let mut si = unsafe {
        ptr::read_unaligned(lpsi.cast::<super::human_cpp_batch1::ScrollInfo>())
    };
    let ok = super::human_cpp_batch1::load_scroll_info(hwnd as usize, n_bar, &mut si);
    if ok {
        // SAFETY: Validated guest SCROLLINFO pointer.
        unsafe {
            ptr::write_unaligned(lpsi.cast::<super::human_cpp_batch1::ScrollInfo>(), si);
        }
    }
    set_last_error(ERROR_SUCCESS);
    i32::from(ok)
});

b13_abi_fn!(pub hle_hide_caret(_hwnd: *mut c_void) -> i32 {
    1
});

// ---- comctl32.dll ----

// Ordinal #380 is `LoadIconMetric(HINSTANCE, PCWSTR, int, HICON*)`.
b13_abi_fn!(pub hle_comctl_ordinal_380_load_icon_metric(
    _hinst: *mut c_void,
    _name: *const u16,
    _lims: i32,
    phico: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(phico) {
        return E_INVALIDARG;
    }
    // SAFETY: Validated guest out pointer.
    unsafe { ptr::write_unaligned(phico, ptr::null_mut()) };
    E_NOTIMPL
});

// ---- ucrtbase.dll (api-ms-win-crt-filesystem / runtime) ----

b13_abi_fn!(pub hle_wfindfirst64i32(
    filespec: *const u16,
    fileinfo: *mut u8,
) -> isize {
    if !is_valid_ptr(filespec) || !is_valid_mut_ptr(fileinfo) {
        set_crt_errno(EINVAL);
        return -1;
    }
    // Sandboxed empty result for unmatched wildcard pattern.
    set_crt_errno(ENOENT);
    -1
});

b13_abi_fn!(pub hle_wfindnext64i32(
    _handle: isize,
    _fileinfo: *mut u8,
) -> i32 {
    set_crt_errno(ENOENT);
    -1
});

b13_abi_fn!(pub hle_get_errno(p_value: *mut i32) -> i32 {
    if !is_valid_mut_ptr(p_value) {
        return EINVAL;
    }
    let val = B13_ERRNO.with(Cell::get);
    // SAFETY: Validated guest out pointer.
    unsafe { ptr::write_unaligned(p_value, val) };
    0
});

// ---- pdh.dll ----

b13_abi_fn!(pub hle_pdh_expand_wild_card_path_w(
    _sz_data_source: *const u16,
    sz_wild_card_path: *const u16,
    _msz_expanded_path_list: *mut u16,
    pcch_path_list_length: *mut u32,
    _dw_flags: u32,
) -> i32 {
    if !is_valid_ptr(sz_wild_card_path) || !is_valid_mut_ptr(pcch_path_list_length) {
        return PDH_INVALID_ARGUMENT;
    }
    // SAFETY: Validated guest out pointer.
    unsafe { ptr::write_unaligned(pcch_path_list_length, 0) };
    PDH_CSTATUS_NO_OBJECT
});

b13_abi_fn!(pub hle_pdh_add_english_counter_a(
    _h_query: *mut c_void,
    sz_full_counter_path: *const u8,
    _dw_user_data: usize,
    ph_counter: *mut *mut c_void,
) -> i32 {
    if !is_valid_ptr(sz_full_counter_path) || !is_valid_mut_ptr(ph_counter) {
        return PDH_INVALID_ARGUMENT;
    }
    // SAFETY: Validated guest out pointer.
    unsafe { ptr::write_unaligned(ph_counter, SYNTHETIC_PDH_COUNTER_A as *mut c_void) };
    0
});

b13_abi_fn!(pub hle_pdh_get_formatted_counter_array_a(
    _h_counter: *mut c_void,
    _dw_format: u32,
    lpdw_buffer_size: *mut u32,
    lpdw_item_count: *mut u32,
    _item_buffer: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(lpdw_buffer_size) || !is_valid_mut_ptr(lpdw_item_count) {
        return PDH_INVALID_ARGUMENT;
    }
    // SAFETY: Validated guest out pointers.
    unsafe {
        ptr::write_unaligned(lpdw_buffer_size, 0);
        ptr::write_unaligned(lpdw_item_count, 0);
    }
    PDH_NO_DATA
});

// ---- crypt32.dll ----

b13_abi_fn!(pub hle_cert_delete_certificate_from_store(
    _p_cert_context: *const c_void,
) -> i32 {
    // Sandboxed: never modify host certificate stores.
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- cabinet.dll ----

b13_abi_fn!(pub hle_create_compressor(
    _algorithm: u32,
    _allocation_routines: *const c_void,
    compressor_handle: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(compressor_handle) {
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(compressor_handle, ptr::null_mut()) };
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b13_abi_fn!(pub hle_compress(
    _compressor_handle: *mut c_void,
    _uncompressed_data: *const c_void,
    _uncompressed_data_size: usize,
    _compressed_buffer: *mut c_void,
    _compressed_buffer_size: usize,
    compressed_data_size: *mut usize,
) -> i32 {
    if is_valid_mut_ptr(compressed_data_size) {
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(compressed_data_size, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b13_abi_fn!(pub hle_close_compressor(_compressor_handle: *mut c_void) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
});

// ---- cldapi.dll ----

b13_abi_fn!(pub hle_cf_dehydrate_placeholder(
    _file_handle: *mut c_void,
    _starting_offset: i64,
    _length: i64,
    _dehydrate_flags: u32,
    _overlapped: *mut c_void,
) -> i32 {
    E_NOTIMPL
});

b13_abi_fn!(pub hle_cf_get_placeholder_info(
    _file_handle: *mut c_void,
    _info_class: u32,
    _info_buffer: *mut c_void,
    _info_buffer_length: u32,
    returned_length: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(returned_length) {
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(returned_length, 0) };
    }
    E_NOTIMPL
});

b13_abi_fn!(pub hle_cf_set_pin_state(
    _file_handle: *mut c_void,
    _pin_state: u32,
    _pin_flags: u32,
    _overlapped: *mut c_void,
) -> i32 {
    E_NOTIMPL
});

// ---- sfc.dll ----

b13_abi_fn!(pub hle_sr_set_restore_point_w(
    _restore_pt_spec: *const c_void,
    status: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(status) {
        // SAFETY: Write `nStatus = ERROR_SERVICE_DISABLED` at start of `STATEMGRSTATUS`.
        unsafe { ptr::write_unaligned(status, ERROR_SERVICE_DISABLED) };
    }
    set_last_error(ERROR_SERVICE_DISABLED);
    0
});

// ---- wofutil.dll ----

b13_abi_fn!(pub hle_wof_is_external_file(
    _file_path: *const u16,
    is_external_file: *mut i32,
    provider: *mut u32,
    _external_file_info: *mut c_void,
    buffer_length: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(is_external_file) {
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(is_external_file, 0) };
    }
    if is_valid_mut_ptr(provider) {
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(provider, 0) };
    }
    if is_valid_mut_ptr(buffer_length) {
        // SAFETY: Validated guest out pointer.
        unsafe { ptr::write_unaligned(buffer_length, 0) };
    }
    S_OK
});

b13_abi_fn!(pub hle_wof_set_file_data_location(
    _file_handle: *mut c_void,
    _provider: u32,
    _external_file_info: *const c_void,
    _length: u32,
) -> i32 {
    E_NOTIMPL
});

// ---- Lookup / Classification ----

/// Classifies whether `(canonical_dll, sym_name)` is implemented by `gui_apps_batch13`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves an export pointer from `gui_apps_batch13`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let dll = canonical_module_name(canonical_dll);
    let addr: usize = match (dll.as_str(), sym_name) {
        ("kernel32.dll" | "kernelbase.dll", "GetPrivateProfileIntW") => {
            hle_get_private_profile_int_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemWow64DirectoryW") => {
            hle_get_system_wow64_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetProcessShutdownParameters") => {
            hle_set_process_shutdown_parameters as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DeleteVolumeMountPointW") => {
            hle_delete_volume_mount_point_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetVolumeMountPointW") => {
            hle_set_volume_mount_point_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateBoundaryDescriptorW") => {
            hle_create_boundary_descriptor_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "AddSIDToBoundaryDescriptor") => {
            hle_add_sid_to_boundary_descriptor as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreatePrivateNamespaceW") => {
            hle_create_private_namespace_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OpenPrivateNamespaceW") => {
            hle_open_private_namespace_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DeleteBoundaryDescriptor") => {
            hle_delete_boundary_descriptor as *const () as usize
        }
        ("advapi32.dll", "OpenEventLogW") => hle_open_event_log_w as *const () as usize,
        ("advapi32.dll", "ReadEventLogW") => hle_read_event_log_w as *const () as usize,
        ("advapi32.dll", "CloseEventLog") => hle_close_event_log as *const () as usize,
        ("advapi32.dll", "ConvertSidToStringSidA") => {
            hle_convert_sid_to_string_sid_a as *const () as usize
        }
        ("user32.dll", "AreDpiAwarenessContextsEqual") => {
            hle_are_dpi_awareness_contexts_equal as *const () as usize
        }
        ("user32.dll", "keybd_event") => hle_keybd_event as *const () as usize,
        ("user32.dll", "GetDialogBaseUnits") => hle_get_dialog_base_units as *const () as usize,
        ("user32.dll", "GetMenuItemID") => hle_get_menu_item_id as *const () as usize,
        ("user32.dll", "GetSubMenu") => hle_get_sub_menu as *const () as usize,
        ("user32.dll", "GetScrollInfo") => hle_get_scroll_info as *const () as usize,
        ("user32.dll", "HideCaret") => hle_hide_caret as *const () as usize,
        ("comctl32.dll", "#380") => hle_comctl_ordinal_380_load_icon_metric as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_wfindfirst64i32") => {
            hle_wfindfirst64i32 as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "_wfindnext64i32") => {
            hle_wfindnext64i32 as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "_get_errno") => hle_get_errno as *const () as usize,
        ("pdh.dll", "PdhExpandWildCardPathW") => {
            hle_pdh_expand_wild_card_path_w as *const () as usize
        }
        ("pdh.dll", "PdhAddEnglishCounterA") => hle_pdh_add_english_counter_a as *const () as usize,
        ("pdh.dll", "PdhGetFormattedCounterArrayA") => {
            hle_pdh_get_formatted_counter_array_a as *const () as usize
        }
        ("crypt32.dll", "CertDeleteCertificateFromStore") => {
            hle_cert_delete_certificate_from_store as *const () as usize
        }
        ("cabinet.dll", "CreateCompressor") => hle_create_compressor as *const () as usize,
        ("cabinet.dll", "Compress") => hle_compress as *const () as usize,
        ("cabinet.dll", "CloseCompressor") => hle_close_compressor as *const () as usize,
        ("cldapi.dll", "CfDehydratePlaceholder") => {
            hle_cf_dehydrate_placeholder as *const () as usize
        }
        ("cldapi.dll", "CfGetPlaceholderInfo") => hle_cf_get_placeholder_info as *const () as usize,
        ("cldapi.dll", "CfSetPinState") => hle_cf_set_pin_state as *const () as usize,
        ("sfc.dll", "SRSetRestorePointW") => hle_sr_set_restore_point_w as *const () as usize,
        ("wofutil.dll", "WofIsExternalFile") => hle_wof_is_external_file as *const () as usize,
        ("wofutil.dll", "WofSetFileDataLocation") => {
            hle_wof_set_file_data_location as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry351_lookup_covers_all_batch13_exports() {
        let cases: &[(&str, &str)] = &[
            ("kernel32.dll", "GetPrivateProfileIntW"),
            ("kernel32.dll", "GetSystemWow64DirectoryW"),
            ("kernel32.dll", "SetProcessShutdownParameters"),
            ("kernel32.dll", "DeleteVolumeMountPointW"),
            ("kernel32.dll", "SetVolumeMountPointW"),
            ("kernel32.dll", "CreateBoundaryDescriptorW"),
            ("kernel32.dll", "AddSIDToBoundaryDescriptor"),
            ("kernel32.dll", "CreatePrivateNamespaceW"),
            ("kernel32.dll", "OpenPrivateNamespaceW"),
            ("kernel32.dll", "DeleteBoundaryDescriptor"),
            ("advapi32.dll", "OpenEventLogW"),
            ("advapi32.dll", "ReadEventLogW"),
            ("advapi32.dll", "CloseEventLog"),
            ("advapi32.dll", "ConvertSidToStringSidA"),
            ("user32.dll", "AreDpiAwarenessContextsEqual"),
            ("user32.dll", "keybd_event"),
            ("user32.dll", "GetDialogBaseUnits"),
            ("user32.dll", "GetMenuItemID"),
            ("user32.dll", "GetSubMenu"),
            ("user32.dll", "GetScrollInfo"),
            ("user32.dll", "HideCaret"),
            ("comctl32.dll", "#380"),
            ("ucrtbase.dll", "_wfindfirst64i32"),
            ("ucrtbase.dll", "_wfindnext64i32"),
            ("ucrtbase.dll", "_get_errno"),
            ("pdh.dll", "PdhExpandWildCardPathW"),
            ("pdh.dll", "PdhAddEnglishCounterA"),
            ("pdh.dll", "PdhGetFormattedCounterArrayA"),
            ("crypt32.dll", "CertDeleteCertificateFromStore"),
            ("cabinet.dll", "CreateCompressor"),
            ("cabinet.dll", "Compress"),
            ("cabinet.dll", "CloseCompressor"),
            ("cldapi.dll", "CfDehydratePlaceholder"),
            ("cldapi.dll", "CfGetPlaceholderInfo"),
            ("cldapi.dll", "CfSetPinState"),
            ("sfc.dll", "SRSetRestorePointW"),
            ("wofutil.dll", "WofIsExternalFile"),
            ("wofutil.dll", "WofSetFileDataLocation"),
        ];
        for (dll, sym) in cases {
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup_win64_os_export({dll}, {sym})"
            );
            assert_eq!(
                super::super::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify_win64_os_symbol({dll}, {sym})"
            );
        }
    }

    #[test]
    fn entry351_batch13_exports_behave_safely() {
        unsafe {
            assert_eq!(
                hle_get_private_profile_int_w(ptr::null(), ptr::null(), 42, ptr::null()),
                42
            );
            let mut wow = [0u16; 64];
            let len = hle_get_system_wow64_directory_w(wow.as_mut_ptr(), wow.len() as u32);
            assert_eq!(
                String::from_utf16_lossy(&wow[..len as usize]),
                "C:\\Windows\\SysWOW64"
            );
            assert_eq!(hle_set_process_shutdown_parameters(0x280, 0), 1);

            // ConvertSidToStringSidA formats S-1-5-32-544 cleanly.
            let mut sid_bytes = [0u8; 16];
            sid_bytes[0] = 1; // Revision
            sid_bytes[1] = 2; // SubAuthorityCount
            sid_bytes[7] = 5; // SECURITY_NT_AUTHORITY
            sid_bytes[8..12].copy_from_slice(&32u32.to_le_bytes());
            sid_bytes[12..16].copy_from_slice(&544u32.to_le_bytes());
            let mut str_sid = ptr::null_mut();
            assert_eq!(
                hle_convert_sid_to_string_sid_a(sid_bytes.as_ptr().cast(), &mut str_sid),
                1
            );
            assert!(!str_sid.is_null());
            let mut s = Vec::new();
            let mut i = 0usize;
            loop {
                let b = ptr::read_unaligned(str_sid.add(i));
                if b == 0 {
                    break;
                }
                s.push(b);
                i += 1;
            }
            assert_eq!(std::str::from_utf8(&s).unwrap(), "S-1-5-32-544");
            super::super::default_os_ext()
                .com
                .task_mem_free(str_sid.cast(), None);

            // DPI / menu / dialog units.
            assert_eq!(hle_are_dpi_awareness_contexts_equal(0x10, 0x10), 1);
            assert_eq!(hle_are_dpi_awareness_contexts_equal(0x10, 0x20), 0);
            assert_eq!(hle_get_dialog_base_units(), DEFAULT_DIALOG_BASE_UNITS);
            assert_eq!(hle_get_menu_item_id(ptr::null_mut(), 0), u32::MAX);
            assert!(hle_get_sub_menu(ptr::null_mut(), 0).is_null());
            assert_eq!(hle_hide_caret(ptr::null_mut()), 1);

            // UCRT wide find returns empty + ENOENT.
            let pat: Vec<u16> = "*.txt\0".encode_utf16().collect();
            let mut fi = [0u8; 64];
            assert_eq!(hle_wfindfirst64i32(pat.as_ptr(), fi.as_mut_ptr()), -1);
            let mut err = 0i32;
            assert_eq!(hle_get_errno(&mut err), 0);
            assert_eq!(err, ENOENT);
            assert_eq!(hle_wfindnext64i32(-1, fi.as_mut_ptr()), -1);

            // PDH / Cabinet / CldApi / SFC / WofUtil fail cleanly without host escape.
            let mut sz = 123u32;
            let mut cnt = 456u32;
            assert_eq!(
                hle_pdh_get_formatted_counter_array_a(
                    ptr::null_mut(),
                    0,
                    &mut sz,
                    &mut cnt,
                    ptr::null_mut()
                ),
                PDH_NO_DATA
            );
            assert_eq!(sz, 0);
            assert_eq!(cnt, 0);

            let mut comp = ptr::null_mut();
            assert_eq!(hle_create_compressor(2, ptr::null(), &mut comp), 0);
            assert!(comp.is_null());
            assert_eq!(hle_close_compressor(ptr::null_mut()), 1);
            assert_eq!(
                hle_cf_set_pin_state(ptr::null_mut(), 0, 0, ptr::null_mut()),
                E_NOTIMPL
            );
            let mut ext = 1i32;
            assert_eq!(
                hle_wof_is_external_file(
                    ptr::null(),
                    &mut ext,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                S_OK
            );
            assert_eq!(ext, 0);
        }
    }
}
