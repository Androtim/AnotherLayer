//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch15`) closing focused Kernel32
//! (memory resource notification, directory change notifications, restart registration, thread
//! process id), Advapi32 (token process creation, kernel object security), SetupAPI (INF driver
//! store lookup), GDI32 (DC state save/restore, brush color, info context, region rect test),
//! User32 (window class query), Shell32 (parent binding, image list, object properties), Shlwapi
//! (URL to path conversion), Ole32 (clipboard flush), PropSys (property coercion/name/desc),
//! IPHlpApi (interface LUID/alias/GUID, IP interface/forward/unicast helpers), USP10 (Uniscribe
//! string analysis stubs), WinHTTP (WebSocket forwarding), WlanApi (profile queries), UCRT
//! (`labs`), and WinRT stream helper exports surfaced while bringing up unmodified strictly
//! permissive Win64 desktop GUI applications on Linux Wayland for Entry #358.
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::winhttp_ext;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NOT_FOUND: u32 = 1168;
const ERROR_NETWORK_UNREACHABLE: u32 = 1231;

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = -2147024809; // 0x80070057
const E_NOTIMPL: i32 = -2147467263; // 0x80004001
const E_NOINTERFACE: i32 = -2147467262; // 0x80004002
const CLR_INVALID: u32 = 0xFFFF_FFFF;

const MIB_IPFORWARDROW_SIZE: usize = 104;
const MIB_UNICASTIPADDRESS_ROW_SIZE: usize = 80;
const IF_MAX_STRING_SIZE: usize = 256;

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
macro_rules! b15_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! b15_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the system ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

unsafe fn write_empty_utf16(buf: *mut u16, len: usize) {
    if is_valid_mut_ptr(buf) && len > 0 {
        unsafe { ptr::write_unaligned(buf, 0) };
    }
}

// ---- kernel32.dll / kernelbase.dll ----

b15_abi_fn!(pub hle_query_memory_resource_notification(
    resource_notification_handle: *mut c_void,
    resource_state: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(resource_state) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if resource_notification_handle.is_null() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    // Report memory condition as not currently triggered (0).
    unsafe { ptr::write_unaligned(resource_state, 0) };
    set_last_error(ERROR_SUCCESS);
    1
});

b15_abi_fn!(pub hle_register_application_restart(
    _pwz_commandline: *const u16,
    _dw_flags: u32,
) -> i32 {
    S_OK
});

b15_abi_fn!(pub hle_read_directory_changes_ex_w(
    _h_directory: *mut c_void,
    _lp_buffer: *mut c_void,
    _n_buffer_length: u32,
    _b_watch_subtree: i32,
    _dw_notify_filter: u32,
    lp_bytes_returned: *mut u32,
    _lp_overlapped: *mut c_void,
    _lp_completion_routine: *mut c_void,
    _read_directory_notify_information_class: u32,
) -> i32 {
    if is_valid_mut_ptr(lp_bytes_returned) {
        unsafe { ptr::write_unaligned(lp_bytes_returned, 0) };
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b15_abi_fn!(pub hle_get_process_id_of_thread(_thread: *mut c_void) -> u32 {
    std::process::id()
});

// ---- advapi32.dll ----

b15_abi_fn!(pub hle_create_process_with_token_w(
    _h_token: *mut c_void,
    _dw_logon_flags: u32,
    _lp_application_name: *const u16,
    _lp_command_line: *mut u16,
    _dw_creation_flags: u32,
    _lp_environment: *mut c_void,
    _lp_current_directory: *const u16,
    _lp_startup_info: *mut c_void,
    _lp_process_information: *mut c_void,
) -> i32 {
    // Sandboxed runtime denies spawning elevated or token-impersonated processes.
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b15_abi_fn!(pub hle_get_kernel_object_security(
    _handle: *mut c_void,
    _requested_information: u32,
    _p_security_descriptor: *mut c_void,
    _n_length: u32,
    lpn_length_needed: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(lpn_length_needed) {
        unsafe { ptr::write_unaligned(lpn_length_needed, 0) };
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b15_abi_fn!(pub hle_set_kernel_object_security(
    _handle: *mut c_void,
    _security_information: u32,
    _p_security_descriptor: *mut c_void,
) -> i32 {
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b15_abi_fn!(pub hle_is_valid_security_descriptor(p_security_descriptor: *mut c_void) -> i32 {
    if is_valid_ptr(p_security_descriptor) {
        // Minimal revision check for SECURITY_DESCRIPTOR header byte (revision == 1).
        let rev = unsafe { *(p_security_descriptor as *const u8) };
        if rev == 1 {
            return 1;
        }
    }
    0
});

// ---- setupapi.dll ----

b15_abi_fn!(pub hle_setup_get_inf_driver_store_location_w(
    _file_name: *const u16,
    _alternate_platform_info: *const c_void,
    _locale_name: *const u16,
    return_buffer: *mut u16,
    return_buffer_size: u32,
    required_size: *mut u32,
) -> i32 {
    unsafe { write_empty_utf16(return_buffer, return_buffer_size as usize) };
    if is_valid_mut_ptr(required_size) {
        unsafe { ptr::write_unaligned(required_size, 0) };
    }
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

// ---- gdi32.dll ----

b15_abi_fn!(pub hle_save_dc(hdc: *mut c_void) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    super::godot_batch4::save_dc_state(hdc as usize)
});

b15_abi_fn!(pub hle_restore_dc(hdc: *mut c_void, n_saved_dc: i32) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    i32::from(super::godot_batch4::restore_dc_state(hdc as usize, n_saved_dc))
});

b15_abi_fn!(pub hle_set_dc_brush_color(hdc: *mut c_void, color: u32) -> u32 {
    if hdc.is_null() {
        return CLR_INVALID;
    }
    super::godot_batch4::set_dc_brush_color(hdc as usize, color)
});

b15_abi_fn!(pub hle_set_dc_pen_color(hdc: *mut c_void, color: u32) -> u32 {
    if hdc.is_null() {
        return CLR_INVALID;
    }
    super::godot_batch4::set_dc_pen_color(hdc as usize, color)
});

b15_abi_fn!(pub hle_set_arc_direction(hdc: *mut c_void, dir: i32) -> i32 {
    if hdc.is_null() || (dir != 1 && dir != 2) {
        return 0;
    }
    // AD_COUNTERCLOCKWISE = 1 (Win32 default).
    1
});

b15_abi_fn!(pub hle_pie(
    hdc: *mut c_void,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    xr1: i32,
    yr1: i32,
    xr2: i32,
    yr2: i32,
) -> i32 {
    if hdc.is_null() {
        return 0;
    }
    let key = hdc as usize;
    let brush = super::godot_batch4::resolve_dc_brush(key);
    let pen = super::godot_batch4::resolve_dc_pen(key);
    let clip = super::godot_batch4::lookup_dc_clip_rect(key);
    super::gdi_raster::draw_pie(
        super::gdi_framebuffer::GdiFramebufferStore::global(),
        key,
        left,
        top,
        right,
        bottom,
        xr1,
        yr1,
        xr2,
        yr2,
        brush,
        pen,
        clip,
    );
    1
});

b15_abi_fn!(pub hle_poly_bezier(hdc: *mut c_void, apt: *const c_void, cpt: u32) -> i32 {
    if hdc.is_null() || !is_valid_ptr(apt) || cpt < 4 || (cpt - 1) % 3 != 0 {
        return 0;
    }
    let key = hdc as usize;
    if let Some(pen) = super::godot_batch4::resolve_dc_pen(key) {
        let count = (cpt as usize).min(1024);
        let raw = apt.cast::<i32>();
        let mut pts = Vec::with_capacity(count);
        for i in 0..count {
            let px = unsafe { ptr::read_unaligned(raw.add(i * 2)) };
            let py = unsafe { ptr::read_unaligned(raw.add(i * 2 + 1)) };
            pts.push((px, py));
        }
        let clip = super::godot_batch4::lookup_dc_clip_rect(key);
        super::gdi_raster::draw_poly_bezier(
            super::gdi_framebuffer::GdiFramebufferStore::global(),
            key,
            &pts,
            pen,
            clip,
        );
    }
    1
});

b15_abi_fn!(pub hle_gdi_gradient_fill(
    hdc: *mut c_void,
    p_vertex: *const c_void,
    n_vertex: u32,
    p_mesh: *const c_void,
    n_mesh: u32,
    ul_mode: u32,
) -> i32 {
    if hdc.is_null()
        || !is_valid_ptr(p_vertex)
        || !is_valid_ptr(p_mesh)
        || n_vertex == 0
        || n_mesh == 0
    {
        return 0;
    }
    let key = hdc as usize;
    let clip = super::godot_batch4::lookup_dc_clip_rect(key);
    let store = super::gdi_framebuffer::GdiFramebufferStore::global();
    let vcount = (n_vertex as usize).min(4096);
    let vbase = p_vertex.cast::<u8>();
    let mut verts = Vec::with_capacity(vcount);
    for i in 0..vcount {
        let off = unsafe { vbase.add(i * 16) };
        let x = unsafe { ptr::read_unaligned(off.cast::<i32>()) };
        let y = unsafe { ptr::read_unaligned(off.add(4).cast::<i32>()) };
        let r = (unsafe { ptr::read_unaligned(off.add(8).cast::<u16>()) } >> 8) as u8;
        let g = (unsafe { ptr::read_unaligned(off.add(10).cast::<u16>()) } >> 8) as u8;
        let b = (unsafe { ptr::read_unaligned(off.add(12).cast::<u16>()) } >> 8) as u8;
        verts.push(super::gdi_raster::GradientVertex { x, y, r, g, b });
    }
    let mcount = (n_mesh as usize).min(4096);
    let mbase = p_mesh.cast::<u8>();
    if ul_mode == 2 {
        // GRADIENT_FILL_TRIANGLE
        for i in 0..mcount {
            let off = unsafe { mbase.add(i * 12) };
            let i0 = unsafe { ptr::read_unaligned(off.cast::<u32>()) } as usize;
            let i1 = unsafe { ptr::read_unaligned(off.add(4).cast::<u32>()) } as usize;
            let i2 = unsafe { ptr::read_unaligned(off.add(8).cast::<u32>()) } as usize;
            if i0 < verts.len() && i1 < verts.len() && i2 < verts.len() {
                super::gdi_raster::fill_gradient_triangle(
                    store,
                    key,
                    verts[i0],
                    verts[i1],
                    verts[i2],
                    clip,
                );
            }
        }
    } else {
        // GRADIENT_FILL_RECT_H (0) / GRADIENT_FILL_RECT_V (1)
        let horizontal = ul_mode == 0;
        for i in 0..mcount {
            let off = unsafe { mbase.add(i * 8) };
            let i0 = unsafe { ptr::read_unaligned(off.cast::<u32>()) } as usize;
            let i1 = unsafe { ptr::read_unaligned(off.add(4).cast::<u32>()) } as usize;
            if i0 < verts.len() && i1 < verts.len() {
                super::gdi_raster::fill_gradient_rect(
                    store,
                    key,
                    verts[i0],
                    verts[i1],
                    horizontal,
                    clip,
                );
            }
        }
    }
    1
});

b15_abi_fn!(pub hle_create_ic_w(
    _psz_driver: *const u16,
    _psz_device: *const u16,
    _psz_port: *const u16,
    _pdm: *const c_void,
) -> *mut c_void {
    ptr::null_mut()
});

b15_abi_fn!(pub hle_rect_in_region(_hrgn: *mut c_void, _lprect: *const c_void) -> i32 {
    0
});

// ---- user32.dll ----

b15_abi_fn!(pub hle_real_get_window_class_w(
    _hwnd: *mut c_void,
    ptsz_class_name: *mut u16,
    cch_class_name_max: u32,
) -> u32 {
    unsafe { write_empty_utf16(ptsz_class_name, cch_class_name_max as usize) };
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

// ---- shell32.dll ----

b15_abi_fn!(pub hle_sh_bind_to_parent(
    _pidl: *const c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
    ppidl_last: *mut *const c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    }
    if is_valid_mut_ptr(ppidl_last) {
        unsafe { ptr::write_unaligned(ppidl_last, ptr::null()) };
    }
    E_NOINTERFACE
});

b15_abi_fn!(pub hle_sh_get_image_list(
    _i_image_list: i32,
    _riid: *const c_void,
    ppv_obj: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv_obj) {
        unsafe { ptr::write_unaligned(ppv_obj, ptr::null_mut()) };
    }
    E_NOINTERFACE
});

b15_abi_fn!(pub hle_sh_object_properties(
    _hwnd: *mut c_void,
    _shop_object_type: u32,
    _psz_object_name: *const u16,
    _psz_property_page: *const u16,
) -> i32 {
    0
});

// ---- shlwapi.dll ----

b15_abi_fn!(pub hle_path_create_from_url_w(
    psz_url: *const u16,
    psz_path: *mut u16,
    pcch_path: *mut u32,
    _dw_flags: u32,
) -> i32 {
    if !is_valid_ptr(psz_url) || !is_valid_mut_ptr(pcch_path) {
        return E_INVALIDARG;
    }
    let mut url_units = Vec::new();
    let mut i = 0usize;
    while i < 4096 {
        let ch = unsafe { ptr::read_unaligned(psz_url.add(i)) };
        if ch == 0 {
            break;
        }
        url_units.push(ch);
        i += 1;
    }
    let s = String::from_utf16_lossy(&url_units);
    let trimmed = s
        .strip_prefix("file:///")
        .or_else(|| s.strip_prefix("FILE:///"))
        .or_else(|| s.strip_prefix("file://"))
        .or_else(|| s.strip_prefix("FILE://"));
    let Some(rest) = trimmed else {
        return E_INVALIDARG;
    };
    let path_str = rest.replace('/', "\\");
    let out_utf16: Vec<u16> = path_str.encode_utf16().chain(Some(0)).collect();
    let cap = unsafe { ptr::read_unaligned(pcch_path) } as usize;
    if !is_valid_mut_ptr(psz_path) || cap < out_utf16.len() {
        unsafe { ptr::write_unaligned(pcch_path, out_utf16.len() as u32) };
        return -2147024774; // HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)
    }
    for (idx, unit) in out_utf16.iter().enumerate() {
        unsafe { ptr::write_unaligned(psz_path.add(idx), *unit) };
    }
    unsafe { ptr::write_unaligned(pcch_path, (out_utf16.len() - 1) as u32) };
    S_OK
});

// ---- ole32.dll ----

b15_abi_fn!(pub hle_ole_flush_clipboard() -> i32 {
    S_OK
});

// ---- propsys.dll ----

b15_abi_fn!(pub hle_ps_coerce_to_canonical_value(
    _key: *const c_void,
    _ppropvar: *mut c_void,
) -> i32 {
    E_NOTIMPL
});

b15_abi_fn!(pub hle_ps_get_name_from_property_key(
    _propkey: *const c_void,
    ppsz_canonical_name: *mut *mut u16,
) -> i32 {
    if is_valid_mut_ptr(ppsz_canonical_name) {
        unsafe { ptr::write_unaligned(ppsz_canonical_name, ptr::null_mut()) };
    }
    E_NOTIMPL
});

b15_abi_fn!(pub hle_ps_get_property_description(
    _propkey: *const c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    }
    E_NOINTERFACE
});

// ---- iphlpapi.dll ----

b15_abi_fn!(pub hle_convert_interface_luid_to_alias(
    _interface_luid: *const c_void,
    interface_alias: *mut u16,
    length: usize,
) -> u32 {
    unsafe { write_empty_utf16(interface_alias, length.min(IF_MAX_STRING_SIZE + 1)) };
    ERROR_NOT_FOUND
});

b15_abi_fn!(pub hle_convert_interface_luid_to_guid(
    _interface_luid: *const c_void,
    interface_guid: *mut u8,
) -> u32 {
    if !is_valid_mut_ptr(interface_guid) {
        return ERROR_INVALID_PARAMETER;
    }
    unsafe { ptr::write_bytes(interface_guid, 0, 16) };
    ERROR_NOT_FOUND
});

b15_abi_fn!(pub hle_convert_interface_alias_to_luid(
    _interface_alias: *const u16,
    interface_luid: *mut u64,
) -> u32 {
    if !is_valid_mut_ptr(interface_luid) {
        return ERROR_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(interface_luid, 0) };
    ERROR_NOT_FOUND
});

b15_abi_fn!(pub hle_convert_interface_guid_to_luid(
    _interface_guid: *const u8,
    interface_luid: *mut u64,
) -> u32 {
    if !is_valid_mut_ptr(interface_luid) {
        return ERROR_INVALID_PARAMETER;
    }
    unsafe { ptr::write_unaligned(interface_luid, 0) };
    ERROR_NOT_FOUND
});

b15_abi_fn!(pub hle_get_ip_interface_entry(_row: *mut c_void) -> u32 {
    ERROR_NOT_FOUND
});

b15_abi_fn!(pub hle_set_ip_interface_entry(_row: *const c_void) -> u32 {
    ERROR_NOT_SUPPORTED
});

b15_abi_fn!(pub hle_initialize_ip_forward_entry(row: *mut u8) -> () {
    if is_valid_mut_ptr(row) {
        unsafe { ptr::write_bytes(row, 0, MIB_IPFORWARDROW_SIZE) };
    }
});

b15_abi_fn!(pub hle_create_ip_forward_entry2(_row: *const c_void) -> u32 {
    ERROR_NETWORK_UNREACHABLE
});

b15_abi_fn!(pub hle_delete_ip_forward_entry2(_row: *const c_void) -> u32 {
    ERROR_NOT_FOUND
});

b15_abi_fn!(pub hle_initialize_unicast_ip_address_entry(row: *mut u8) -> () {
    if is_valid_mut_ptr(row) {
        unsafe { ptr::write_bytes(row, 0, MIB_UNICASTIPADDRESS_ROW_SIZE) };
    }
});

b15_abi_fn!(pub hle_get_unicast_ip_address_entry(_row: *mut c_void) -> u32 {
    ERROR_NOT_FOUND
});

b15_abi_fn!(pub hle_create_unicast_ip_address_entry(_row: *const c_void) -> u32 {
    ERROR_NOT_SUPPORTED
});

b15_abi_fn!(pub hle_delete_unicast_ip_address_entry(_row: *const c_void) -> u32 {
    ERROR_NOT_FOUND
});

// ---- usp10.dll (Uniscribe headless stubs) ----

b15_abi_fn!(pub hle_script_string_analyse(
    _hdc: *mut c_void,
    _p_string: *const c_void,
    _c_string: i32,
    _c_glyphs: i32,
    _i_charset: i32,
    _dw_flags: u32,
    _i_req_width: i32,
    _ps_control: *mut c_void,
    _ps_state: *mut c_void,
    _pi_dx: *const i32,
    _p_tabdef: *mut c_void,
    _pb_in_class: *const u8,
    p_ssa: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(p_ssa) {
        unsafe { ptr::write_unaligned(p_ssa, ptr::null_mut()) };
    }
    E_NOTIMPL
});

b15_abi_fn!(pub hle_script_string_free(p_ssa: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(p_ssa) {
        unsafe { ptr::write_unaligned(p_ssa, ptr::null_mut()) };
    }
    S_OK
});

b15_abi_fn!(pub hle_script_string_out(
    _ssa: *mut c_void,
    _i_x: i32,
    _i_y: i32,
    _u_options: u32,
    _prc: *const c_void,
    _i_min_sel: i32,
    _i_max_sel: i32,
    _f_disabled: i32,
) -> i32 {
    E_NOTIMPL
});

b15_abi_fn!(pub hle_script_string_cp_to_x(
    _ssa: *mut c_void,
    _icp: i32,
    _f_trailing: i32,
    p_x: *mut i32,
) -> i32 {
    if is_valid_mut_ptr(p_x) {
        unsafe { ptr::write_unaligned(p_x, 0) };
    }
    E_NOTIMPL
});

b15_abi_fn!(pub hle_script_string_p_size(_ssa: *mut c_void) -> *const c_void {
    ptr::null()
});

// ---- winhttp.dll (forwarding for direct Batch15 callers) ----

b15_abi_fn!(pub hle_winhttp_websocket_complete_upgrade(
    h_request: *mut c_void,
    p_context: usize,
) -> *mut c_void {
    // SAFETY: The caller supplies the same WinHTTP handle and context to both entry points.
    unsafe { winhttp_ext::hle_complete_upgrade(h_request as usize, p_context) as *mut c_void }
});

b15_abi_fn!(pub hle_winhttp_websocket_send(
    h_websocket: *mut c_void,
    e_buffer_type: u32,
    pv_buffer: *const c_void,
    dw_buffer_length: u32,
) -> u32 {
    // SAFETY: The caller supplies the WinHTTP input buffer for the documented length.
    unsafe { winhttp_ext::hle_send(h_websocket as usize, e_buffer_type, pv_buffer, dw_buffer_length) }
});

b15_abi_fn!(pub hle_winhttp_websocket_receive(
    h_websocket: *mut c_void,
    pv_buffer: *mut c_void,
    dw_buffer_length: u32,
    pdw_bytes_read: *mut u32,
    pe_buffer_type: *mut u32,
) -> u32 {
    // SAFETY: The caller supplies the writable buffer and outputs required by WinHTTP.
    unsafe {
        winhttp_ext::hle_receive(
            h_websocket as usize,
            pv_buffer,
            dw_buffer_length,
            pdw_bytes_read,
            pe_buffer_type,
        )
    }
});

b15_abi_fn!(pub hle_winhttp_websocket_shutdown(
    h_websocket: *mut c_void,
    us_status: u16,
    pv_reason: *const c_void,
    dw_reason_length: u32,
) -> u32 {
    // SAFETY: The caller supplies the WinHTTP reason buffer for the documented length.
    unsafe { winhttp_ext::hle_shutdown(h_websocket as usize, us_status, pv_reason, dw_reason_length) }
});

// ---- wlanapi.dll ----

b15_abi_fn!(pub hle_wlan_get_profile(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _str_profile_name: *const u16,
    _p_reserved: *mut c_void,
    pstr_profile_xml: *mut *mut u16,
    _pdw_flags: *mut u32,
    _pdw_granted_access: *mut u32,
) -> u32 {
    if is_valid_mut_ptr(pstr_profile_xml) {
        unsafe { ptr::write_unaligned(pstr_profile_xml, ptr::null_mut()) };
    }
    ERROR_NOT_FOUND
});

b15_abi_fn!(pub hle_wlan_get_profile_list(
    _h_client_handle: *mut c_void,
    _p_interface_guid: *const c_void,
    _p_reserved: *mut c_void,
    pp_profile_list: *mut *mut c_void,
) -> u32 {
    if is_valid_mut_ptr(pp_profile_list) {
        unsafe { ptr::write_unaligned(pp_profile_list, ptr::null_mut()) };
    }
    ERROR_NOT_FOUND
});

// ---- ucrtbase.dll ----

b15_abi_fn!(pub hle_labs(n: i32) -> i32 {
    // Win64 LLP64 `long` is 32-bit signed.
    n.wrapping_abs()
});

// ---- api-ms-win-shcore-stream-winrt-l1-1-0.dll ----

b15_abi_fn!(pub hle_create_random_access_stream_over_stream(
    _stream: *mut c_void,
    _options: u32,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    }
    E_NOTIMPL
});

/// Classifies `gui_apps_batch15` exports as implemented in pure-Rust HLE.
#[must_use]
pub fn classify_export(dll: &str, sym: &str) -> Option<ImportResolution> {
    if lookup_export(dll, sym).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

/// Resolves `gui_apps_batch15` `extern "win64"` export function addresses.
#[must_use]
pub fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let canonical = canonical_module_name(dll);
    let addr = match (canonical.as_str(), sym) {
        ("kernel32.dll" | "kernelbase.dll", "QueryMemoryResourceNotification") => {
            hle_query_memory_resource_notification as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RegisterApplicationRestart") => {
            hle_register_application_restart as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReadDirectoryChangesExW") => {
            hle_read_directory_changes_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcessIdOfThread") => {
            hle_get_process_id_of_thread as *const () as usize
        }
        ("advapi32.dll", "CreateProcessWithTokenW") => {
            hle_create_process_with_token_w as *const () as usize
        }
        ("advapi32.dll", "GetKernelObjectSecurity") => {
            hle_get_kernel_object_security as *const () as usize
        }
        ("advapi32.dll", "SetKernelObjectSecurity") => {
            hle_set_kernel_object_security as *const () as usize
        }
        ("advapi32.dll", "IsValidSecurityDescriptor") => {
            hle_is_valid_security_descriptor as *const () as usize
        }
        ("setupapi.dll", "SetupGetInfDriverStoreLocationW") => {
            hle_setup_get_inf_driver_store_location_w as *const () as usize
        }
        ("gdi32.dll", "SaveDC") => hle_save_dc as *const () as usize,
        ("gdi32.dll", "RestoreDC") => hle_restore_dc as *const () as usize,
        ("gdi32.dll", "SetDCBrushColor") => hle_set_dc_brush_color as *const () as usize,
        ("gdi32.dll", "SetDCPenColor") => hle_set_dc_pen_color as *const () as usize,
        ("gdi32.dll", "SetArcDirection") => hle_set_arc_direction as *const () as usize,
        ("gdi32.dll", "Pie") => hle_pie as *const () as usize,
        ("gdi32.dll", "PolyBezier") => hle_poly_bezier as *const () as usize,
        ("gdi32.dll", "GdiGradientFill") | ("msimg32.dll", "GradientFill") => {
            hle_gdi_gradient_fill as *const () as usize
        }
        ("gdi32.dll", "CreateICW") => hle_create_ic_w as *const () as usize,
        ("gdi32.dll", "RectInRegion") => hle_rect_in_region as *const () as usize,
        ("user32.dll", "RealGetWindowClassW") => hle_real_get_window_class_w as *const () as usize,
        ("shell32.dll", "SHBindToParent") => hle_sh_bind_to_parent as *const () as usize,
        ("shell32.dll", "SHGetImageList") => hle_sh_get_image_list as *const () as usize,
        ("shell32.dll", "SHObjectProperties") => hle_sh_object_properties as *const () as usize,
        ("shlwapi.dll", "PathCreateFromUrlW") => hle_path_create_from_url_w as *const () as usize,
        ("ole32.dll", "OleFlushClipboard") => hle_ole_flush_clipboard as *const () as usize,
        ("propsys.dll", "PSCoerceToCanonicalValue") => {
            hle_ps_coerce_to_canonical_value as *const () as usize
        }
        ("propsys.dll", "PSGetNameFromPropertyKey") => {
            hle_ps_get_name_from_property_key as *const () as usize
        }
        ("propsys.dll", "PSGetPropertyDescription") => {
            hle_ps_get_property_description as *const () as usize
        }
        ("iphlpapi.dll", "ConvertInterfaceLuidToAlias") => {
            hle_convert_interface_luid_to_alias as *const () as usize
        }
        ("iphlpapi.dll", "ConvertInterfaceLuidToGuid") => {
            hle_convert_interface_luid_to_guid as *const () as usize
        }
        ("iphlpapi.dll", "ConvertInterfaceAliasToLuid") => {
            hle_convert_interface_alias_to_luid as *const () as usize
        }
        ("iphlpapi.dll", "ConvertInterfaceGuidToLuid") => {
            hle_convert_interface_guid_to_luid as *const () as usize
        }
        ("iphlpapi.dll", "GetIpInterfaceEntry") => hle_get_ip_interface_entry as *const () as usize,
        ("iphlpapi.dll", "SetIpInterfaceEntry") => hle_set_ip_interface_entry as *const () as usize,
        ("iphlpapi.dll", "InitializeIpForwardEntry") => {
            hle_initialize_ip_forward_entry as *const () as usize
        }
        ("iphlpapi.dll", "CreateIpForwardEntry2") => {
            hle_create_ip_forward_entry2 as *const () as usize
        }
        ("iphlpapi.dll", "DeleteIpForwardEntry2") => {
            hle_delete_ip_forward_entry2 as *const () as usize
        }
        ("iphlpapi.dll", "InitializeUnicastIpAddressEntry") => {
            hle_initialize_unicast_ip_address_entry as *const () as usize
        }
        ("iphlpapi.dll", "GetUnicastIpAddressEntry") => {
            hle_get_unicast_ip_address_entry as *const () as usize
        }
        ("iphlpapi.dll", "CreateUnicastIpAddressEntry") => {
            hle_create_unicast_ip_address_entry as *const () as usize
        }
        ("iphlpapi.dll", "DeleteUnicastIpAddressEntry") => {
            hle_delete_unicast_ip_address_entry as *const () as usize
        }
        ("usp10.dll", "ScriptStringAnalyse") => hle_script_string_analyse as *const () as usize,
        ("usp10.dll", "ScriptStringFree") => hle_script_string_free as *const () as usize,
        ("usp10.dll", "ScriptStringOut") => hle_script_string_out as *const () as usize,
        ("usp10.dll", "ScriptStringCPtoX") => hle_script_string_cp_to_x as *const () as usize,
        ("usp10.dll", "ScriptString_pSize") => hle_script_string_p_size as *const () as usize,
        (
            "winhttp.dll",
            "WinHttpWebSocketCompleteUpgrade"
            | "WinHttpWebSocketSend"
            | "WinHttpWebSocketReceive"
            | "WinHttpWebSocketShutdown",
        ) => return winhttp_ext::lookup_export(sym),
        ("wlanapi.dll", "WlanGetProfile") => hle_wlan_get_profile as *const () as usize,
        ("wlanapi.dll", "WlanGetProfileList") => hle_wlan_get_profile_list as *const () as usize,
        ("ucrtbase.dll", "labs") => hle_labs as *const () as usize,
        (
            "api-ms-win-shcore-stream-winrt-l1-1-0.dll" | "shcore.dll",
            "CreateRandomAccessStreamOverStream",
        ) => hle_create_random_access_stream_over_stream as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::{lock_global_os_ext_for_test, lookup_win64_os_export};

    #[test]
    fn entry358_lookup_covers_all_batch15_exports() {
        let exports = [
            ("kernel32.dll", "QueryMemoryResourceNotification"),
            ("kernel32.dll", "RegisterApplicationRestart"),
            ("kernel32.dll", "ReadDirectoryChangesExW"),
            ("kernel32.dll", "GetProcessIdOfThread"),
            ("advapi32.dll", "CreateProcessWithTokenW"),
            ("advapi32.dll", "GetKernelObjectSecurity"),
            ("advapi32.dll", "SetKernelObjectSecurity"),
            ("advapi32.dll", "IsValidSecurityDescriptor"),
            ("setupapi.dll", "SetupGetInfDriverStoreLocationW"),
            ("gdi32.dll", "SaveDC"),
            ("gdi32.dll", "RestoreDC"),
            ("gdi32.dll", "SetDCBrushColor"),
            ("gdi32.dll", "SetDCPenColor"),
            ("gdi32.dll", "SetArcDirection"),
            ("gdi32.dll", "Pie"),
            ("gdi32.dll", "PolyBezier"),
            ("gdi32.dll", "GdiGradientFill"),
            ("msimg32.dll", "GradientFill"),
            ("gdi32.dll", "CreateICW"),
            ("gdi32.dll", "RectInRegion"),
            ("user32.dll", "RealGetWindowClassW"),
            ("shell32.dll", "SHBindToParent"),
            ("shell32.dll", "SHGetImageList"),
            ("shell32.dll", "SHObjectProperties"),
            ("shlwapi.dll", "PathCreateFromUrlW"),
            ("ole32.dll", "OleFlushClipboard"),
            ("propsys.dll", "PSCoerceToCanonicalValue"),
            ("propsys.dll", "PSGetNameFromPropertyKey"),
            ("propsys.dll", "PSGetPropertyDescription"),
            ("iphlpapi.dll", "ConvertInterfaceLuidToAlias"),
            ("iphlpapi.dll", "ConvertInterfaceLuidToGuid"),
            ("iphlpapi.dll", "ConvertInterfaceAliasToLuid"),
            ("iphlpapi.dll", "ConvertInterfaceGuidToLuid"),
            ("iphlpapi.dll", "GetIpInterfaceEntry"),
            ("iphlpapi.dll", "SetIpInterfaceEntry"),
            ("iphlpapi.dll", "InitializeIpForwardEntry"),
            ("iphlpapi.dll", "CreateIpForwardEntry2"),
            ("iphlpapi.dll", "DeleteIpForwardEntry2"),
            ("iphlpapi.dll", "InitializeUnicastIpAddressEntry"),
            ("iphlpapi.dll", "GetUnicastIpAddressEntry"),
            ("iphlpapi.dll", "CreateUnicastIpAddressEntry"),
            ("iphlpapi.dll", "DeleteUnicastIpAddressEntry"),
            ("usp10.dll", "ScriptStringAnalyse"),
            ("usp10.dll", "ScriptStringFree"),
            ("usp10.dll", "ScriptStringOut"),
            ("usp10.dll", "ScriptStringCPtoX"),
            ("usp10.dll", "ScriptString_pSize"),
            ("winhttp.dll", "WinHttpWebSocketCompleteUpgrade"),
            ("winhttp.dll", "WinHttpWebSocketSend"),
            ("winhttp.dll", "WinHttpWebSocketReceive"),
            ("winhttp.dll", "WinHttpWebSocketShutdown"),
            ("wlanapi.dll", "WlanGetProfile"),
            ("wlanapi.dll", "WlanGetProfileList"),
            ("ucrtbase.dll", "labs"),
            (
                "api-ms-win-shcore-stream-winrt-l1-1-0.dll",
                "CreateRandomAccessStreamOverStream",
            ),
        ];
        assert_eq!(exports.len(), 55);
        for (dll, sym) in exports {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify {dll}!{sym}"
            );
            let global_address = lookup_win64_os_export(dll, sym);
            assert!(global_address.is_some(), "global lookup {dll}!{sym}");
            if dll == "winhttp.dll" {
                let canonical = winhttp_ext::lookup_export(sym).expect("canonical WinHTTP export");
                assert_eq!(
                    lookup_export(dll, sym),
                    Some(canonical),
                    "batch15 lookup {dll}!{sym}"
                );
                assert_eq!(global_address, Some(canonical), "global lookup {dll}!{sym}");
            }
        }
    }

    #[test]
    fn entry358_batch15_exports_behave_safely() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        unsafe {
            let mut state = 9i32;
            assert_eq!(
                hle_query_memory_resource_notification(1usize as *mut c_void, &mut state),
                1
            );
            assert_eq!(state, 0);
            assert_eq!(hle_register_application_restart(ptr::null(), 0), S_OK);
            assert_eq!(
                hle_get_process_id_of_thread(ptr::null_mut()),
                std::process::id()
            );
            assert_eq!(hle_labs(-42), 42);
            assert_eq!(hle_labs(17), 17);

            let mut bytes = 99u32;
            assert_eq!(
                hle_read_directory_changes_ex_w(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    0,
                    0,
                    &mut bytes,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                0
            );
            assert_eq!(bytes, 0);

            assert_eq!(hle_save_dc(1usize as *mut c_void), 1);
            assert_eq!(hle_restore_dc(1usize as *mut c_void, 1), 1);
            assert_eq!(hle_set_dc_brush_color(ptr::null_mut(), 0), CLR_INVALID);
            assert_eq!(
                hle_set_dc_brush_color(1usize as *mut c_void, 0),
                0x00FF_FFFF
            );
            assert!(hle_create_ic_w(ptr::null(), ptr::null(), ptr::null(), ptr::null()).is_null());
            assert_eq!(hle_rect_in_region(ptr::null_mut(), ptr::null()), 0);

            let mut sd = [1u8; 20];
            assert_eq!(hle_is_valid_security_descriptor(sd.as_mut_ptr().cast()), 1);
            sd[0] = 2;
            assert_eq!(hle_is_valid_security_descriptor(sd.as_mut_ptr().cast()), 0);

            let url: Vec<u16> = "file:///C:/test/doc.txt"
                .encode_utf16()
                .chain(Some(0))
                .collect();
            let mut out = [0u16; 64];
            let mut cap = out.len() as u32;
            assert_eq!(
                hle_path_create_from_url_w(url.as_ptr(), out.as_mut_ptr(), &mut cap, 0),
                S_OK
            );
            let parsed = String::from_utf16_lossy(&out[..cap as usize]);
            assert_eq!(parsed, r"C:\test\doc.txt");

            let mut alias = [b'X' as u16; 8];
            assert_eq!(
                hle_convert_interface_luid_to_alias(ptr::null(), alias.as_mut_ptr(), alias.len()),
                ERROR_NOT_FOUND
            );
            assert_eq!(alias[0], 0);
            let mut luid = 55u64;
            assert_eq!(
                hle_convert_interface_alias_to_luid(ptr::null(), &mut luid),
                ERROR_NOT_FOUND
            );
            assert_eq!(luid, 0);
            let mut fwd = [0xAAu8; MIB_IPFORWARDROW_SIZE];
            hle_initialize_ip_forward_entry(fwd.as_mut_ptr());
            assert!(fwd.iter().all(|&b| b == 0));
            let mut uni = [0xBBu8; MIB_UNICASTIPADDRESS_ROW_SIZE];
            hle_initialize_unicast_ip_address_entry(uni.as_mut_ptr());
            assert!(uni.iter().all(|&b| b == 0));

            let mut ssa = 1usize as *mut c_void;
            assert_eq!(
                hle_script_string_analyse(
                    ptr::null_mut(),
                    ptr::null(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    &mut ssa
                ),
                E_NOTIMPL
            );
            assert!(ssa.is_null());
            assert_eq!(hle_script_string_free(&mut ssa), S_OK);
            assert!(hle_script_string_p_size(ptr::null_mut()).is_null());

            let mut read = 9u32;
            let receive = hle_winhttp_websocket_receive(
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut read,
                ptr::null_mut(),
            );
            let shutdown = hle_winhttp_websocket_shutdown(ptr::null_mut(), 1000, ptr::null(), 0);
            assert_eq!(
                (receive, read, shutdown),
                (ERROR_INVALID_HANDLE, 9, ERROR_INVALID_HANDLE)
            );

            let mut xml = 1usize as *mut u16;
            assert_eq!(
                hle_wlan_get_profile(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut xml,
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                ERROR_NOT_FOUND
            );
            assert!(xml.is_null());

            let mut ppv = 1usize as *mut c_void;
            assert_eq!(
                hle_create_random_access_stream_over_stream(
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    &mut ppv
                ),
                E_NOTIMPL
            );
            assert!(ppv.is_null());
        }
    }
}
