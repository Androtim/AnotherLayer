//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch14`) closing focused Win32,
//! User32 (display affinity), PSAPI (mapped file name), Shell32 (folder browse ANSI),
//! GDI32 (D3DKMT / clip rect), Kernel32 (package info, hardlink enumeration, mitigation
//! policy, activation contexts), Advapi32 (transacted registry delete), KTMW32 (transactions),
//! MSI (product info query), IPHlpApi (route / ICMP echo), WevtApi (Windows Event Log), and
//! WlanApi exports surfaced while bringing up unmodified strictly permissive Win64 desktop
//! GUI applications on Linux Wayland for Entry #355.
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_HANDLE_EOF: u32 = 38;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NO_MORE_ITEMS: u32 = 259;
const ERROR_NOT_FOUND: u32 = 1168;
const ERROR_NETWORK_UNREACHABLE: u32 = 1231;
const ERROR_UNKNOWN_PRODUCT: u32 = 1605;
const ERROR_RESOURCE_DATA_NOT_FOUND: u32 = 1812;
const APPMODEL_ERROR_NO_PACKAGE: i32 = 15700;

const STATUS_SUCCESS: i32 = 0;
const SIMPLEREGION: i32 = 2;
const WDA_NONE: u32 = 0;
const INVALID_HANDLE_VALUE: isize = -1;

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

#[cfg(target_arch = "x86_64")]
macro_rules! b14_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! b14_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the system ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- user32.dll ----

b14_abi_fn!(pub hle_get_window_display_affinity(
    hwnd: *mut c_void,
    pdw_affinity: *mut u32,
) -> i32 {
    if !is_valid_mut_ptr(pdw_affinity) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if hwnd.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    unsafe { ptr::write_unaligned(pdw_affinity, WDA_NONE) };
    set_last_error(0);
    1
});

// ---- psapi.dll ----

b14_abi_fn!(pub hle_get_mapped_file_name_w(
    h_process: *mut c_void,
    lpv: *mut c_void,
    lp_filename: *mut u16,
    n_size: u32,
) -> u32 {
    // Delegate to the existing sandboxed K32GetMappedFileNameW semantics.
    unsafe {
        super::bgfx_wgpu_100::hle_k32_get_mapped_file_name_w(
            h_process,
            lpv.cast_const(),
            lp_filename,
            n_size,
        )
    }
});

// ---- shell32.dll ----

b14_abi_fn!(pub hle_sh_browse_for_folder_a(_lpbi: *mut c_void) -> *mut c_void {
    // Headless sandboxed folder picker cancels cleanly without host UI.
    ptr::null_mut()
});

b14_abi_fn!(pub hle_sh_get_path_from_id_list_a(
    _pidl: *const c_void,
    psz_path: *mut u8,
) -> i32 {
    if is_valid_mut_ptr(psz_path) {
        unsafe { ptr::write_unaligned(psz_path, 0) };
    }
    0
});

// ---- gdi32.dll ----

b14_abi_fn!(pub hle_d3dkmt_set_process_scheduling_priority_class(
    _h_process: *mut c_void,
    _priority: u32,
) -> i32 {
    STATUS_SUCCESS
});

/// Partial layout for `D3DKMT_ENUMADAPTERS2` (first field `NumAdapters: ULONG`, second `pAdapters`).
#[repr(C)]
struct D3dkmtEnumAdapters2Header {
    num_adapters: u32,
}

b14_abi_fn!(pub hle_d3dkmt_enum_adapters2(p_data: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(p_data) {
        return 0xC000_000Du32 as i32; // STATUS_INVALID_PARAMETER
    }
    unsafe {
        let hdr = p_data.cast::<D3dkmtEnumAdapters2Header>();
        ptr::write_unaligned(&mut (*hdr).num_adapters, 0);
    }
    STATUS_SUCCESS
});

b14_abi_fn!(pub hle_exclude_clip_rect(
    _hdc: *mut c_void,
    _left: i32,
    _top: i32,
    _right: i32,
    _bottom: i32,
) -> i32 {
    SIMPLEREGION
});

// ---- kernel32.dll ----

b14_abi_fn!(pub hle_get_current_package_info(
    _flags: u32,
    buffer_length: *mut u32,
    _buffer: *mut u8,
    count: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(buffer_length) {
        unsafe { ptr::write_unaligned(buffer_length, 0) };
    }
    if is_valid_mut_ptr(count) {
        unsafe { ptr::write_unaligned(count, 0) };
    }
    APPMODEL_ERROR_NO_PACKAGE
});

b14_abi_fn!(pub hle_find_first_file_name_w(
    _lp_file_name: *const u16,
    _dw_flags: u32,
    string_length: *mut u32,
    link_name: *mut u16,
) -> isize {
    if is_valid_mut_ptr(string_length) {
        unsafe { ptr::write_unaligned(string_length, 0) };
    }
    if is_valid_mut_ptr(link_name) {
        unsafe { ptr::write_unaligned(link_name, 0) };
    }
    set_last_error(ERROR_HANDLE_EOF);
    INVALID_HANDLE_VALUE
});

b14_abi_fn!(pub hle_find_next_file_name_w(
    _h_find_stream: isize,
    string_length: *mut u32,
    link_name: *mut u16,
) -> i32 {
    if is_valid_mut_ptr(string_length) {
        unsafe { ptr::write_unaligned(string_length, 0) };
    }
    if is_valid_mut_ptr(link_name) {
        unsafe { ptr::write_unaligned(link_name, 0) };
    }
    set_last_error(ERROR_NO_MORE_FILES);
    0
});

b14_abi_fn!(pub hle_set_process_mitigation_policy(
    _mitigation_policy: i32,
    _lp_buffer: *const c_void,
    _dw_length: usize,
) -> i32 {
    set_last_error(0);
    1
});

b14_abi_fn!(pub hle_activate_act_ctx(
    _h_act_ctx: *mut c_void,
    lp_cookie: *mut usize,
) -> i32 {
    if is_valid_mut_ptr(lp_cookie) {
        unsafe { ptr::write_unaligned(lp_cookie, 0) };
    }
    set_last_error(0);
    1
});

b14_abi_fn!(pub hle_create_act_ctx_w(_p_act_ctx: *const c_void) -> isize {
    set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
    INVALID_HANDLE_VALUE
});

// ---- advapi32.dll ----

b14_abi_fn!(pub hle_reg_delete_key_transacted_w(
    _h_key: *mut c_void,
    _lp_sub_key: *const u16,
    _sam_desired: u32,
    _reserved: u32,
    _h_transaction: *mut c_void,
    _p_extended_parameter: *mut c_void,
) -> u32 {
    ERROR_FILE_NOT_FOUND
});

// ---- ktmw32.dll ----

b14_abi_fn!(pub hle_create_transaction(
    _lp_transaction_attributes: *mut c_void,
    _uow: *mut c_void,
    _create_options: u32,
    _isolation_level: u32,
    _isolation_flags: u32,
    _timeout: u32,
    _description: *mut u16,
) -> isize {
    set_last_error(ERROR_NOT_SUPPORTED);
    INVALID_HANDLE_VALUE
});

b14_abi_fn!(pub hle_commit_transaction(_transaction_handle: isize) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

// ---- msi.dll ----

b14_abi_fn!(pub hle_msi_get_product_info_ex_w(
    _sz_product_code: *const u16,
    _sz_user_sid: *const u16,
    _dw_context: u32,
    _sz_property: *const u16,
    sz_value: *mut u16,
    pcch_value: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(sz_value) {
        unsafe { ptr::write_unaligned(sz_value, 0) };
    }
    if is_valid_mut_ptr(pcch_value) {
        unsafe { ptr::write_unaligned(pcch_value, 0) };
    }
    ERROR_UNKNOWN_PRODUCT
});

// ---- iphlpapi.dll ----

b14_abi_fn!(pub hle_get_best_route(
    _dw_dest_addr: u32,
    _dw_source_addr: u32,
    _p_best_route: *mut c_void,
) -> u32 {
    ERROR_NETWORK_UNREACHABLE
});

b14_abi_fn!(pub hle_icmp_send_echo2(
    _icmp_handle: *mut c_void,
    _event: *mut c_void,
    _apc_routine: *mut c_void,
    _apc_context: *mut c_void,
    _destination_address: u32,
    _request_data: *mut c_void,
    _request_size: u16,
    _request_options: *mut c_void,
    _reply_buffer: *mut c_void,
    _reply_size: u32,
    _timeout: u32,
) -> u32 {
    set_last_error(ERROR_NETWORK_UNREACHABLE);
    0
});

// ---- wevtapi.dll ----

b14_abi_fn!(pub hle_evt_query(
    _session: *mut c_void,
    _path: *const u16,
    _query: *const u16,
    _flags: u32,
) -> *mut c_void {
    set_last_error(ERROR_ACCESS_DENIED);
    ptr::null_mut()
});

b14_abi_fn!(pub hle_evt_next(
    _result_set: *mut c_void,
    _events_size: u32,
    _events: *mut *mut c_void,
    _timeout: u32,
    _flags: u32,
    returned: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(returned) {
        unsafe { ptr::write_unaligned(returned, 0) };
    }
    set_last_error(ERROR_NO_MORE_ITEMS);
    0
});

b14_abi_fn!(pub hle_evt_render(
    _context: *mut c_void,
    _fragment: *mut c_void,
    _flags: u32,
    _buffer_size: u32,
    _buffer: *mut c_void,
    buffer_used: *mut u32,
    property_count: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(buffer_used) {
        unsafe { ptr::write_unaligned(buffer_used, 0) };
    }
    if is_valid_mut_ptr(property_count) {
        unsafe { ptr::write_unaligned(property_count, 0) };
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b14_abi_fn!(pub hle_evt_close(_object: *mut c_void) -> i32 {
    set_last_error(0);
    1
});

// ---- wlanapi.dll ----

b14_abi_fn!(pub hle_wlan_connect(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _p_connection_parameters: *const c_void,
    _p_reserved: *mut c_void,
) -> u32 {
    ERROR_NOT_SUPPORTED
});

b14_abi_fn!(pub hle_wlan_delete_profile(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _str_profile_name: *const u16,
    _p_reserved: *mut c_void,
) -> u32 {
    ERROR_NOT_FOUND
});

b14_abi_fn!(pub hle_wlan_disconnect(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _p_reserved: *mut c_void,
) -> u32 {
    ERROR_NOT_SUPPORTED
});

b14_abi_fn!(pub hle_wlan_register_notification(
    _h_client_handle: *mut c_void,
    _dw_notif_source: u32,
    _b_ignore_duplicate: i32,
    _func_callback: *mut c_void,
    _p_callback_context: *mut c_void,
    _p_reserved: *mut c_void,
    pdw_prev_notif_source: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(pdw_prev_notif_source) {
        unsafe { ptr::write_unaligned(pdw_prev_notif_source, 0) };
    }
    ERROR_NOT_SUPPORTED
});

b14_abi_fn!(pub hle_wlan_set_profile(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _dw_flags: u32,
    str_profile_xml: *const u16,
    _str_all_user_profile_security: *const u16,
    _b_overwrite: i32,
    _p_reserved: *mut c_void,
    pdw_reason_code: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(pdw_reason_code) {
        unsafe { ptr::write_unaligned(pdw_reason_code, 0) };
    }
    if !is_valid_ptr(str_profile_xml) {
        return ERROR_INVALID_PARAMETER;
    }
    ERROR_NOT_SUPPORTED
});

/// Classifies `gui_apps_batch14` exports for `al-hle` import resolution.
#[must_use]
pub fn classify_export(dll: &str, sym: &str) -> Option<ImportResolution> {
    let canonical = canonical_module_name(dll);
    match (canonical.as_str(), sym) {
        ("user32.dll", "GetWindowDisplayAffinity")
        | ("psapi.dll", "GetMappedFileNameW")
        | ("shell32.dll", "SHBrowseForFolderA" | "SHGetPathFromIDListA")
        | (
            "gdi32.dll",
            "D3DKMTSetProcessSchedulingPriorityClass" | "D3DKMTEnumAdapters2" | "ExcludeClipRect",
        )
        | (
            "kernel32.dll" | "kernelbase.dll",
            "GetCurrentPackageInfo"
            | "FindFirstFileNameW"
            | "FindNextFileNameW"
            | "SetProcessMitigationPolicy"
            | "ActivateActCtx"
            | "CreateActCtxW",
        )
        | ("advapi32.dll", "RegDeleteKeyTransactedW")
        | ("ktmw32.dll", "CreateTransaction" | "CommitTransaction")
        | ("msi.dll", "MsiGetProductInfoExW")
        | ("iphlpapi.dll", "GetBestRoute" | "IcmpSendEcho2")
        | ("wevtapi.dll", "EvtQuery" | "EvtNext" | "EvtRender" | "EvtClose")
        | (
            "wlanapi.dll",
            "WlanConnect"
            | "WlanDeleteProfile"
            | "WlanDisconnect"
            | "WlanRegisterNotification"
            | "WlanSetProfile",
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves `gui_apps_batch14` `extern "win64"` export function addresses.
#[must_use]
pub fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let canonical = canonical_module_name(dll);
    let addr = match (canonical.as_str(), sym) {
        ("user32.dll", "GetWindowDisplayAffinity") => {
            hle_get_window_display_affinity as *const () as usize
        }
        ("psapi.dll", "GetMappedFileNameW") => hle_get_mapped_file_name_w as *const () as usize,
        ("shell32.dll", "SHBrowseForFolderA") => hle_sh_browse_for_folder_a as *const () as usize,
        ("shell32.dll", "SHGetPathFromIDListA") => {
            hle_sh_get_path_from_id_list_a as *const () as usize
        }
        ("gdi32.dll", "D3DKMTSetProcessSchedulingPriorityClass") => {
            hle_d3dkmt_set_process_scheduling_priority_class as *const () as usize
        }
        ("gdi32.dll", "D3DKMTEnumAdapters2") => hle_d3dkmt_enum_adapters2 as *const () as usize,
        ("gdi32.dll", "ExcludeClipRect") => hle_exclude_clip_rect as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentPackageInfo") => {
            hle_get_current_package_info as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileNameW") => {
            hle_find_first_file_name_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindNextFileNameW") => {
            hle_find_next_file_name_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetProcessMitigationPolicy") => {
            hle_set_process_mitigation_policy as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ActivateActCtx") => {
            hle_activate_act_ctx as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateActCtxW") => {
            hle_create_act_ctx_w as *const () as usize
        }
        ("advapi32.dll", "RegDeleteKeyTransactedW") => {
            hle_reg_delete_key_transacted_w as *const () as usize
        }
        ("ktmw32.dll", "CreateTransaction") => hle_create_transaction as *const () as usize,
        ("ktmw32.dll", "CommitTransaction") => hle_commit_transaction as *const () as usize,
        ("msi.dll", "MsiGetProductInfoExW") => hle_msi_get_product_info_ex_w as *const () as usize,
        ("iphlpapi.dll", "GetBestRoute") => hle_get_best_route as *const () as usize,
        ("iphlpapi.dll", "IcmpSendEcho2") => hle_icmp_send_echo2 as *const () as usize,
        ("wevtapi.dll", "EvtQuery") => hle_evt_query as *const () as usize,
        ("wevtapi.dll", "EvtNext") => hle_evt_next as *const () as usize,
        ("wevtapi.dll", "EvtRender") => hle_evt_render as *const () as usize,
        ("wevtapi.dll", "EvtClose") => hle_evt_close as *const () as usize,
        ("wlanapi.dll", "WlanConnect") => hle_wlan_connect as *const () as usize,
        ("wlanapi.dll", "WlanDeleteProfile") => hle_wlan_delete_profile as *const () as usize,
        ("wlanapi.dll", "WlanDisconnect") => hle_wlan_disconnect as *const () as usize,
        ("wlanapi.dll", "WlanRegisterNotification") => {
            hle_wlan_register_notification as *const () as usize
        }
        ("wlanapi.dll", "WlanSetProfile") => hle_wlan_set_profile as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;

    #[test]
    fn entry355_lookup_covers_all_batch14_exports() {
        let exports = [
            ("user32.dll", "GetWindowDisplayAffinity"),
            ("psapi.dll", "GetMappedFileNameW"),
            ("shell32.dll", "SHBrowseForFolderA"),
            ("shell32.dll", "SHGetPathFromIDListA"),
            ("gdi32.dll", "D3DKMTSetProcessSchedulingPriorityClass"),
            ("gdi32.dll", "D3DKMTEnumAdapters2"),
            ("gdi32.dll", "ExcludeClipRect"),
            ("kernel32.dll", "GetCurrentPackageInfo"),
            ("kernel32.dll", "FindFirstFileNameW"),
            ("kernel32.dll", "FindNextFileNameW"),
            ("kernel32.dll", "SetProcessMitigationPolicy"),
            ("kernel32.dll", "ActivateActCtx"),
            ("kernel32.dll", "CreateActCtxW"),
            ("advapi32.dll", "RegDeleteKeyTransactedW"),
            ("ktmw32.dll", "CreateTransaction"),
            ("ktmw32.dll", "CommitTransaction"),
            ("msi.dll", "MsiGetProductInfoExW"),
            ("iphlpapi.dll", "GetBestRoute"),
            ("iphlpapi.dll", "IcmpSendEcho2"),
            ("wevtapi.dll", "EvtQuery"),
            ("wevtapi.dll", "EvtNext"),
            ("wevtapi.dll", "EvtRender"),
            ("wevtapi.dll", "EvtClose"),
            ("wlanapi.dll", "WlanConnect"),
            ("wlanapi.dll", "WlanDeleteProfile"),
            ("wlanapi.dll", "WlanDisconnect"),
            ("wlanapi.dll", "WlanRegisterNotification"),
            ("wlanapi.dll", "WlanSetProfile"),
        ];
        assert_eq!(exports.len(), 28);
        for (dll, sym) in exports {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "global lookup {dll}!{sym}"
            );
        }
    }

    #[test]
    fn entry355_batch14_exports_behave_safely() {
        unsafe {
            let mut aff = 99u32;
            assert_eq!(
                hle_get_window_display_affinity(0x10001usize as *mut c_void, &mut aff),
                1
            );
            assert_eq!(aff, WDA_NONE);
            assert_eq!(
                hle_get_window_display_affinity(ptr::null_mut(), &mut aff),
                0
            );

            assert!(hle_sh_browse_for_folder_a(ptr::null_mut()).is_null());
            let mut ansi_path = [b'X'; 8];
            assert_eq!(
                hle_sh_get_path_from_id_list_a(ptr::null(), ansi_path.as_mut_ptr()),
                0
            );
            assert_eq!(ansi_path[0], 0);

            assert_eq!(
                hle_d3dkmt_set_process_scheduling_priority_class(ptr::null_mut(), 2),
                STATUS_SUCCESS
            );
            let mut enum_hdr = D3dkmtEnumAdapters2Header { num_adapters: 7 };
            assert_eq!(
                hle_d3dkmt_enum_adapters2((&mut enum_hdr as *mut D3dkmtEnumAdapters2Header).cast()),
                STATUS_SUCCESS
            );
            assert_eq!(enum_hdr.num_adapters, 0);
            assert_eq!(
                hle_exclude_clip_rect(ptr::null_mut(), 0, 0, 10, 10),
                SIMPLEREGION
            );

            let mut buflen = 99u32;
            let mut count = 99u32;
            assert_eq!(
                hle_get_current_package_info(0, &mut buflen, ptr::null_mut(), &mut count),
                APPMODEL_ERROR_NO_PACKAGE
            );
            assert_eq!(buflen, 0);
            assert_eq!(count, 0);

            let mut len = 5u32;
            let mut name = [1u16; 4];
            assert_eq!(
                hle_find_first_file_name_w(ptr::null(), 0, &mut len, name.as_mut_ptr()),
                INVALID_HANDLE_VALUE
            );
            assert_eq!(len, 0);
            assert_eq!(name[0], 0);
            assert_eq!(
                hle_find_next_file_name_w(INVALID_HANDLE_VALUE, &mut len, name.as_mut_ptr()),
                0
            );
            assert_eq!(hle_set_process_mitigation_policy(0, ptr::null(), 0), 1);

            let mut cookie = 77usize;
            assert_eq!(hle_activate_act_ctx(ptr::null_mut(), &mut cookie), 1);
            assert_eq!(cookie, 0);
            assert_eq!(hle_create_act_ctx_w(ptr::null()), INVALID_HANDLE_VALUE);

            assert_eq!(
                hle_reg_delete_key_transacted_w(
                    ptr::null_mut(),
                    ptr::null(),
                    0,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!(
                hle_create_transaction(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                    ptr::null_mut()
                ),
                INVALID_HANDLE_VALUE
            );
            assert_eq!(hle_commit_transaction(INVALID_HANDLE_VALUE), 0);

            let mut val = [b'A' as u16; 4];
            let mut val_len = 4u32;
            assert_eq!(
                hle_msi_get_product_info_ex_w(
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    val.as_mut_ptr(),
                    &mut val_len
                ),
                ERROR_UNKNOWN_PRODUCT
            );
            assert_eq!(val[0], 0);
            assert_eq!(val_len, 0);

            assert_eq!(
                hle_get_best_route(0, 0, ptr::null_mut()),
                ERROR_NETWORK_UNREACHABLE
            );
            assert_eq!(
                hle_icmp_send_echo2(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    0
                ),
                0
            );

            assert!(hle_evt_query(ptr::null_mut(), ptr::null(), ptr::null(), 0).is_null());
            let mut ret = 5u32;
            assert_eq!(
                hle_evt_next(ptr::null_mut(), 0, ptr::null_mut(), 0, 0, &mut ret),
                0
            );
            assert_eq!(ret, 0);
            assert_eq!(hle_evt_close(ptr::null_mut()), 1);

            assert_eq!(
                hle_wlan_connect(ptr::null_mut(), ptr::null(), ptr::null(), ptr::null_mut()),
                ERROR_NOT_SUPPORTED
            );
            assert_eq!(
                hle_wlan_disconnect(ptr::null_mut(), ptr::null(), ptr::null_mut()),
                ERROR_NOT_SUPPORTED
            );
            assert_eq!(
                hle_wlan_delete_profile(ptr::null_mut(), ptr::null(), ptr::null(), ptr::null_mut()),
                ERROR_NOT_FOUND
            );
            let mut prev = 9u32;
            assert_eq!(
                hle_wlan_register_notification(
                    ptr::null_mut(),
                    0,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut prev
                ),
                ERROR_NOT_SUPPORTED
            );
            assert_eq!(prev, 0);
            let mut reason = 9u32;
            assert_eq!(
                hle_wlan_set_profile(
                    ptr::null_mut(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    &mut reason
                ),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(reason, 0);
        }
    }
}
