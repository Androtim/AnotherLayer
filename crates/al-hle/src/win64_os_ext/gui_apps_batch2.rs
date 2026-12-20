//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch2`) closing remaining Win32,
//! shell, power, session, audio activation, printing, and threadpool gaps surfaced while
//! bringing up additional unmodified permissive Win64 desktop GUI applications on Linux:
//! - `spotifast.exe` (MIT, native Rust desktop application)
//! - `gridcraft.exe` (Apache-2.0, pure Rust spreadsheet application)
//! - `GeminiWatermarkTool.exe` (MIT, native C++ desktop GUI utility)
//!
//! Zero external crates, zero host device/registry/printer escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::ole32::hle_co_task_mem_alloc;
use super::{
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, E_FAIL, E_NOTIMPL, E_POINTER,
    S_OK,
};
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(test)]
const DXGI_ERROR_UNSUPPORTED: i32 = 0x887A_0004u32 as i32;
const ERROR_INVALID_FUNCTION: u32 = 1;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PRINTER_NAME: u32 = 1801;
const WAIT_OBJECT_0: u32 = 0;
const WAIT_FAILED: u32 = 0xFFFF_FFFF;

const POWER_HANDLE_BASE: usize = 0x5057_0001;
const TP_WAIT_HANDLE_BASE: usize = 0x5457_0001;
const TP_TIMER_HANDLE_BASE: usize = 0x5454_0001;

const SHSTOCKICONINFO_MIN_SIZE: u32 = 4;

static NEXT_POWER_HANDLE: AtomicUsize = AtomicUsize::new(POWER_HANDLE_BASE);
static NEXT_TP_WAIT_HANDLE: AtomicUsize = AtomicUsize::new(TP_WAIT_HANDLE_BASE);
static NEXT_TP_TIMER_HANDLE: AtomicUsize = AtomicUsize::new(TP_TIMER_HANDLE_BASE);

static POWER_HANDLES: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
static TP_WAIT_HANDLES: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
static TP_TIMER_HANDLES: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();

fn power_handles() -> &'static Mutex<BTreeSet<usize>> {
    POWER_HANDLES.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn tp_wait_handles() -> &'static Mutex<BTreeSet<usize>> {
    TP_WAIT_HANDLES.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn tp_timer_handles() -> &'static Mutex<BTreeSet<usize>> {
    TP_TIMER_HANDLES.get_or_init(|| Mutex::new(BTreeSet::new()))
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
macro_rules! b2_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b2_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- kernel32.dll: Process Info, Sync, Threadpool Wait & Timer ----

b2_abi_fn!(pub hle_set_process_information(
    process: *mut c_void,
    info_class: u32,
    info: *const c_void,
    info_size: u32,
) -> i32 {
    let _ = (process, info_class);
    if !is_valid_ptr(info) || info_size == 0 {
        return 0;
    }
    1
});

b2_abi_fn!(pub hle_get_process_information(
    process: *mut c_void,
    info_class: u32,
    info: *mut c_void,
    info_size: u32,
) -> i32 {
    let _ = (process, info_class);
    if !is_valid_mut_ptr(info) || info_size == 0 {
        return 0;
    }
    ptr::write_bytes(info.cast::<u8>(), 0, info_size as usize);
    let _ = ERROR_NOT_SUPPORTED;
    0
});

b2_abi_fn!(pub hle_signal_object_and_wait(
    object_to_signal: *mut c_void,
    object_to_wait_on: *mut c_void,
    milliseconds: u32,
    alertable: i32,
) -> u32 {
    let _ = alertable;
    if object_to_signal.is_null() || object_to_wait_on.is_null() {
        return WAIT_FAILED;
    }
    let _ = super::cli_batch5_ext::hle_wsa_set_event(object_to_signal);
    let rel_timeout_100ns: i64 = -i64::from(milliseconds).saturating_mul(10_000);
    let timeout_ptr = if milliseconds == u32::MAX {
        ptr::null()
    } else {
        &rel_timeout_100ns
    };
    let status = super::cli_batch7_ext::hle_nt_wait_for_single_object(
        object_to_wait_on,
        u8::from(alertable != 0),
        timeout_ptr,
    );
    match status {
        0 => WAIT_OBJECT_0,
        0x0000_0080 => 0x0000_0080,
        0x0000_0102 => 0x0000_0102,
        _ => WAIT_FAILED,
    }
});

b2_abi_fn!(pub hle_create_threadpool_wait(
    callback: *mut c_void,
    context: *mut c_void,
    environ: *mut c_void,
) -> *mut c_void {
    let _ = (context, environ);
    if callback.is_null() {
        return ptr::null_mut();
    }
    let id = NEXT_TP_WAIT_HANDLE.fetch_add(1, Ordering::Relaxed);
    tp_wait_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id);
    id as *mut c_void
});

b2_abi_fn!(pub hle_set_threadpool_wait(
    pw: *mut c_void,
    h: *mut c_void,
    timeout: *const i64,
) -> () {
    let _ = (pw, h, timeout);
});

b2_abi_fn!(pub hle_close_threadpool_wait(pw: *mut c_void) -> () {
    if pw.is_null() {
        return;
    }
    tp_wait_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(pw as usize));
});

b2_abi_fn!(pub hle_create_threadpool_timer(
    callback: *mut c_void,
    context: *mut c_void,
    environ: *mut c_void,
) -> *mut c_void {
    let _ = (context, environ);
    if callback.is_null() {
        return ptr::null_mut();
    }
    let id = NEXT_TP_TIMER_HANDLE.fetch_add(1, Ordering::Relaxed);
    tp_timer_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id);
    id as *mut c_void
});

b2_abi_fn!(pub hle_set_threadpool_timer(
    pt: *mut c_void,
    due_time: *const i64,
    period: u32,
    window_length: u32,
) -> () {
    let _ = (pt, due_time, period, window_length);
});

b2_abi_fn!(pub hle_wait_for_threadpool_timer_callbacks(
    pt: *mut c_void,
    cancel_pending: i32,
) -> () {
    let _ = (pt, cancel_pending);
});

b2_abi_fn!(pub hle_close_threadpool_timer(pt: *mut c_void) -> () {
    if pt.is_null() {
        return;
    }
    tp_timer_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(pt as usize));
});

// ---- advapi32.dll ----

b2_abi_fn!(pub hle_reg_delete_key_value_w(
    hkey: *mut c_void,
    sub_key: *const u16,
    value_name: *const u16,
) -> u32 {
    let _ = (hkey, sub_key, value_name);
    ERROR_FILE_NOT_FOUND
});

// ---- shell32.dll ----

b2_abi_fn!(pub hle_sh_get_stock_icon_info(
    siid: i32,
    flags: u32,
    psii: *mut c_void,
) -> i32 {
    let _ = (siid, flags);
    if !is_valid_mut_ptr(psii) {
        return E_POINTER;
    }
    let cb_size = ptr::read_unaligned(psii.cast::<u32>());
    if cb_size < SHSTOCKICONINFO_MIN_SIZE {
        return E_FAIL;
    }
    if cb_size as usize > 4 {
        ptr::write_bytes(psii.cast::<u8>().add(4), 0, cb_size as usize - 4);
    }
    E_FAIL
});

// ---- wtsapi32.dll ----

b2_abi_fn!(pub hle_wts_register_session_notification(
    hwnd: *mut c_void,
    flags: u32,
) -> i32 {
    let _ = flags;
    i32::from(!hwnd.is_null())
});

b2_abi_fn!(pub hle_wts_unregister_session_notification(hwnd: *mut c_void) -> i32 {
    i32::from(!hwnd.is_null())
});

// ---- powrprof.dll ----

b2_abi_fn!(pub hle_power_register_suspend_resume_notification(
    flags: u32,
    recipient: *mut c_void,
    registration_handle: *mut *mut c_void,
) -> u32 {
    let _ = flags;
    if !is_valid_mut_ptr(registration_handle) || recipient.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    let id = NEXT_POWER_HANDLE.fetch_add(1, Ordering::Relaxed);
    power_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id);
    ptr::write_unaligned(registration_handle, id as *mut c_void);
    ERROR_SUCCESS
});

b2_abi_fn!(pub hle_power_unregister_suspend_resume_notification(
    registration_handle: *mut c_void,
) -> u32 {
    if registration_handle.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    power_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(registration_handle as usize));
    ERROR_SUCCESS
});

b2_abi_fn!(pub hle_power_setting_register_notification(
    setting_guid: *const u8,
    flags: u32,
    recipient: *mut c_void,
    registration_handle: *mut *mut c_void,
) -> u32 {
    let _ = (setting_guid, flags);
    if !is_valid_mut_ptr(registration_handle) || recipient.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    let id = NEXT_POWER_HANDLE.fetch_add(1, Ordering::Relaxed);
    power_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id);
    ptr::write_unaligned(registration_handle, id as *mut c_void);
    ERROR_SUCCESS
});

b2_abi_fn!(pub hle_power_setting_unregister_notification(
    registration_handle: *mut c_void,
) -> u32 {
    if registration_handle.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    power_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(registration_handle as usize));
    ERROR_SUCCESS
});

// ---- ole32.dll ----

b2_abi_fn!(pub hle_string_from_iid(rclsid: *const u8, lplpsz: *mut *mut u16) -> i32 {
    if !is_valid_mut_ptr(lplpsz) {
        return E_POINTER;
    }
    ptr::write_unaligned(lplpsz, ptr::null_mut());
    if !is_valid_ptr(rclsid) {
        return E_POINTER;
    }
    let bytes = std::slice::from_raw_parts(rclsid, 16);
    let data1 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let data2 = u16::from_le_bytes([bytes[4], bytes[5]]);
    let data3 = u16::from_le_bytes([bytes[6], bytes[7]]);
    let formatted = format!(
        "{{{data1:08X}-{data2:04X}-{data3:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]
    );
    let mut wide: Vec<u16> = formatted.encode_utf16().collect();
    wide.push(0);
    let byte_len = wide.len() * 2;
    let buf = hle_co_task_mem_alloc(byte_len).cast::<u16>();
    if buf.is_null() {
        return E_FAIL;
    }
    ptr::copy_nonoverlapping(wide.as_ptr(), buf, wide.len());
    ptr::write_unaligned(lplpsz, buf);
    S_OK
});

// ---- user32.dll ----

b2_abi_fn!(pub hle_get_sys_color(index: i32) -> u32 {
    // Standard Windows light-theme RGB COLORREF values (0x00BBGGRR).
    match index {
        0 => 0x00C8_C8C8, // COLOR_SCROLLBAR
        1 => 0x0000_0000, // COLOR_BACKGROUND
        2 => 0x00D1_B499, // COLOR_ACTIVECAPTION
        3 => 0x00DB_CDBF, // COLOR_INACTIVECAPTION
        4 => 0x00F0_F0F0, // COLOR_MENU
        5 => 0x00FF_FFFF, // COLOR_WINDOW
        6 => 0x0064_6464, // COLOR_WINDOWFRAME
        7 => 0x0000_0000, // COLOR_MENUTEXT
        8 => 0x0000_0000, // COLOR_WINDOWTEXT
        9 => 0x0000_0000, // COLOR_CAPTIONTEXT
        10 => 0x00EA_D1B4, // COLOR_ACTIVEBORDER
        11 => 0x00FC_F7F4, // COLOR_INACTIVEBORDER
        12 => 0x00AB_ABAB, // COLOR_APPWORKSPACE
        13 => 0x00D7_7800, // COLOR_HIGHLIGHT
        14 => 0x00FF_FFFF, // COLOR_HIGHLIGHTTEXT
        15 => 0x00F0_F0F0, // COLOR_BTNFACE
        16 => 0x00A0_A0A0, // COLOR_BTNSHADOW
        17 => 0x006D_6D6D, // COLOR_GRAYTEXT
        18 => 0x0000_0000, // COLOR_BTNTEXT
        19 => 0x0000_0000, // COLOR_INACTIVECAPTIONTEXT
        20 => 0x00FF_FFFF, // COLOR_BTNHIGHLIGHT
        21 => 0x0069_6969, // COLOR_3DDKSHADOW
        22 => 0x00E3_E3E3, // COLOR_3DLIGHT
        23 => 0x0000_0000, // COLOR_INFOTEXT
        24 => 0x00E1_FFFF, // COLOR_INFOBK
        26 => 0x00CC_6600, // COLOR_HOTLIGHT
        27 => 0x00EA_D1B9, // COLOR_GRADIENTACTIVECAPTION
        28 => 0x00F2_E4D7, // COLOR_GRADIENTINACTIVECAPTION
        29 => 0x00FF_9933, // COLOR_MENUHILIGHT
        30 => 0x00F0_F0F0, // COLOR_MENUBAR
        _ => 0,
    }
});

b2_abi_fn!(pub hle_enum_thread_windows(
    thread_id: u32,
    callback: *mut c_void,
    lparam: isize,
) -> i32 {
    let _ = (thread_id, callback, lparam);
    1
});

b2_abi_fn!(pub hle_get_physical_cursor_pos(point: *mut i32) -> i32 {
    if !is_valid_mut_ptr(point) {
        return 0;
    }
    ptr::write_unaligned(point, 0);
    ptr::write_unaligned(point.add(1), 0);
    1
});

b2_abi_fn!(pub hle_window_from_physical_point(x: i32, y: i32) -> *mut c_void {
    let _ = (x, y);
    ptr::null_mut()
});

// ---- msimg32.dll ----

b2_abi_fn!(pub hle_alpha_blend(
    hdc_dest: *mut c_void,
    x_origin_dest: i32,
    y_origin_dest: i32,
    w_dest: i32,
    h_dest: i32,
    hdc_src: *mut c_void,
    x_origin_src: i32,
    y_origin_src: i32,
    w_src: i32,
    h_src: i32,
    blend_fn: u32,
) -> i32 {
    let _ = (
        x_origin_dest,
        y_origin_dest,
        w_dest,
        h_dest,
        x_origin_src,
        y_origin_src,
        w_src,
        h_src,
        blend_fn,
    );
    i32::from(!hdc_dest.is_null() && !hdc_src.is_null())
});

// ---- mmdevapi.dll ----

b2_abi_fn!(pub hle_activate_audio_interface_async(
    device_interface_path: *const u16,
    riid: *const u8,
    activation_params: *mut c_void,
    completion_handler: *mut c_void,
    activation_operation: *mut *mut c_void,
) -> i32 {
    let _ = (device_interface_path, riid, activation_params, completion_handler);
    if !is_valid_mut_ptr(activation_operation) {
        return E_POINTER;
    }
    ptr::write_unaligned(activation_operation, ptr::null_mut());
    E_NOTIMPL
});

// ---- d3d11.dll ----

b2_abi_fn!(pub hle_d3d11_create_device(
    adapter: *mut c_void,
    driver_type: u32,
    software: *mut c_void,
    flags: u32,
    feature_levels: *const u32,
    feature_level_count: u32,
    sdk_version: u32,
    out_device: *mut *mut c_void,
    out_feature_level: *mut u32,
    out_immediate_context: *mut *mut c_void,
) -> i32 {
    crate::d3d11_com::hle_d3d11_create_device(
        adapter,
        driver_type,
        software,
        flags,
        feature_levels,
        feature_level_count,
        sdk_version,
        out_device,
        out_feature_level,
        out_immediate_context,
    )
});

b2_abi_fn!(pub hle_d3d11_create_device_and_swap_chain(
    adapter: *mut c_void,
    driver_type: u32,
    software: *mut c_void,
    flags: u32,
    feature_levels: *const u32,
    feature_level_count: u32,
    sdk_version: u32,
    p_swap_chain_desc: *const crate::d3d12_com::DxgiSwapChainDesc,
    pp_swap_chain: *mut *mut c_void,
    out_device: *mut *mut c_void,
    out_feature_level: *mut u32,
    out_immediate_context: *mut *mut c_void,
) -> i32 {
    crate::d3d11_com::hle_d3d11_create_device_and_swap_chain(
        adapter,
        driver_type,
        software,
        flags,
        feature_levels,
        feature_level_count,
        sdk_version,
        p_swap_chain_desc,
        pp_swap_chain,
        out_device,
        out_feature_level,
        out_immediate_context,
    )
});

// ---- wintrust.dll ----

b2_abi_fn!(pub hle_crypt_cat_admin_calc_hash_from_file_handle2(
    h_cat_admin: *mut c_void,
    h_file: *mut c_void,
    pcb_hash: *mut u32,
    pb_hash: *mut u8,
    dw_flags: u32,
) -> i32 {
    let _ = (h_cat_admin, h_file, pcb_hash, pb_hash, dw_flags);
    let _ = ERROR_INVALID_FUNCTION;
    0
});

// ---- winspool.drv ----

b2_abi_fn!(pub hle_open_printer_w(
    printer_name: *const u16,
    ph_printer: *mut *mut c_void,
    p_default: *mut c_void,
) -> i32 {
    let _ = (printer_name, p_default);
    if is_valid_mut_ptr(ph_printer) {
        ptr::write_unaligned(ph_printer, ptr::null_mut());
    }
    let _ = ERROR_INVALID_PRINTER_NAME;
    0
});

b2_abi_fn!(pub hle_close_printer(h_printer: *mut c_void) -> i32 {
    i32::from(!h_printer.is_null())
});

b2_abi_fn!(pub hle_get_default_printer_w(
    buffer: *mut u16,
    pcch_buffer: *mut u32,
) -> i32 {
    let _ = buffer;
    if is_valid_mut_ptr(pcch_buffer) {
        ptr::write_unaligned(pcch_buffer, 0);
    }
    0
});

b2_abi_fn!(pub hle_enum_printers_w(
    flags: u32,
    name: *const u16,
    level: u32,
    p_printer_enum: *mut u8,
    cb_buf: u32,
    pcb_needed: *mut u32,
    pc_returned: *mut u32,
) -> i32 {
    let _ = (flags, name, level, p_printer_enum, cb_buf);
    if is_valid_mut_ptr(pcb_needed) {
        ptr::write_unaligned(pcb_needed, 0);
    }
    if is_valid_mut_ptr(pc_returned) {
        ptr::write_unaligned(pc_returned, 0);
    }
    1
});

b2_abi_fn!(pub hle_document_properties_w(
    hwnd: *mut c_void,
    h_printer: *mut c_void,
    device_name: *const u16,
    dev_mode_output: *mut c_void,
    dev_mode_input: *const c_void,
    f_mode: u32,
) -> i32 {
    let _ = (hwnd, h_printer, device_name, dev_mode_output, dev_mode_input, f_mode);
    -1
});

b2_abi_fn!(pub hle_find_first_printer_change_notification(
    h_printer: *mut c_void,
    fdw_filter: u32,
    fdw_options: u32,
    p_printer_notify_options: *mut c_void,
) -> *mut c_void {
    let _ = (h_printer, fdw_filter, fdw_options, p_printer_notify_options);
    // INVALID_HANDLE_VALUE: sandboxed runtime exposes no host print spooler.
    (-1isize) as *mut c_void
});

b2_abi_fn!(pub hle_find_next_printer_change_notification(
    h_change: *mut c_void,
    pdw_change: *mut u32,
    p_printer_notify_options: *mut c_void,
    pp_printer_notify_info: *mut *mut c_void,
) -> i32 {
    let _ = (h_change, p_printer_notify_options);
    if is_valid_mut_ptr(pdw_change) {
        ptr::write_unaligned(pdw_change, 0);
    }
    if is_valid_mut_ptr(pp_printer_notify_info) {
        ptr::write_unaligned(pp_printer_notify_info, ptr::null_mut());
    }
    0
});

b2_abi_fn!(pub hle_find_close_printer_change_notification(h_change: *mut c_void) -> i32 {
    i32::from(!h_change.is_null() && h_change != (-1isize) as *mut c_void)
});

b2_abi_fn!(pub hle_free_printer_notify_info(p_printer_notify_info: *mut c_void) -> i32 {
    i32::from(is_valid_mut_ptr(p_printer_notify_info))
});

b2_abi_fn!(pub hle_get_job_w(
    h_printer: *mut c_void,
    job_id: u32,
    level: u32,
    p_job: *mut u8,
    cb_buf: u32,
    pcb_needed: *mut u32,
) -> i32 {
    let _ = (h_printer, job_id, level, p_job, cb_buf);
    if is_valid_mut_ptr(pcb_needed) {
        ptr::write_unaligned(pcb_needed, 0);
    }
    0
});

// ---- prntvpt.dll ----

b2_abi_fn!(pub hle_pt_open_provider(
    psz_printer_name: *const u16,
    dw_version: u32,
    ph_provider: *mut *mut c_void,
) -> i32 {
    let _ = (psz_printer_name, dw_version);
    if is_valid_mut_ptr(ph_provider) {
        ptr::write_unaligned(ph_provider, ptr::null_mut());
    }
    E_FAIL
});

b2_abi_fn!(pub hle_pt_close_provider(h_provider: *mut c_void) -> i32 {
    let _ = h_provider;
    S_OK
});

b2_abi_fn!(pub hle_pt_get_print_capabilities(
    h_provider: *mut c_void,
    p_print_ticket: *mut c_void,
    p_capabilities: *mut c_void,
    pbstr_error_message: *mut *mut u16,
) -> i32 {
    let _ = (h_provider, p_print_ticket, p_capabilities);
    if is_valid_mut_ptr(pbstr_error_message) {
        ptr::write_unaligned(pbstr_error_message, ptr::null_mut());
    }
    E_FAIL
});

b2_abi_fn!(pub hle_pt_convert_dev_mode_to_print_ticket(
    h_provider: *mut c_void,
    cb_dev_mode: u32,
    p_dev_mode: *const c_void,
    scope: u32,
    p_print_ticket: *mut c_void,
) -> i32 {
    let _ = (h_provider, cb_dev_mode, p_dev_mode, scope, p_print_ticket);
    E_FAIL
});

b2_abi_fn!(pub hle_pt_convert_print_ticket_to_dev_mode(
    h_provider: *mut c_void,
    p_print_ticket: *mut c_void,
    base_dev_mode_type: u32,
    scope: u32,
    pcb_dev_mode: *mut u32,
    pp_dev_mode: *mut *mut c_void,
    pbstr_error_message: *mut *mut u16,
) -> i32 {
    let _ = (h_provider, p_print_ticket, base_dev_mode_type, scope);
    if is_valid_mut_ptr(pcb_dev_mode) {
        ptr::write_unaligned(pcb_dev_mode, 0);
    }
    if is_valid_mut_ptr(pp_dev_mode) {
        ptr::write_unaligned(pp_dev_mode, ptr::null_mut());
    }
    if is_valid_mut_ptr(pbstr_error_message) {
        ptr::write_unaligned(pbstr_error_message, ptr::null_mut());
    }
    E_FAIL
});

b2_abi_fn!(pub hle_pt_merge_and_validate_print_ticket(
    h_provider: *mut c_void,
    p_base_ticket: *mut c_void,
    p_delta_ticket: *mut c_void,
    scope: u32,
    p_result_ticket: *mut c_void,
    pbstr_error_message: *mut *mut u16,
) -> i32 {
    let _ = (h_provider, p_base_ticket, p_delta_ticket, scope, p_result_ticket);
    if is_valid_mut_ptr(pbstr_error_message) {
        ptr::write_unaligned(pbstr_error_message, ptr::null_mut());
    }
    E_FAIL
});

b2_abi_fn!(pub hle_pt_release_memory(p_buffer: *mut c_void) -> i32 {
    let _ = p_buffer;
    S_OK
});

// ---- windows.data.pdf.dll & shcore.dll ----

b2_abi_fn!(pub hle_pdf_create_renderer(
    p_device: *mut c_void,
    pp_renderer: *mut *mut c_void,
) -> i32 {
    let _ = p_device;
    if is_valid_mut_ptr(pp_renderer) {
        ptr::write_unaligned(pp_renderer, ptr::null_mut());
    }
    E_NOTIMPL
});

b2_abi_fn!(pub hle_create_random_access_stream_on_file(
    file_path: *const u16,
    access_mode: u32,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    let _ = (file_path, access_mode, riid);
    if is_valid_mut_ptr(ppv) {
        ptr::write_unaligned(ppv, ptr::null_mut());
    }
    E_NOTIMPL
});

b2_abi_fn!(pub hle_create_stream_over_random_access_stream(
    random_access_stream: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    let _ = (random_access_stream, riid);
    if is_valid_mut_ptr(ppv) {
        ptr::write_unaligned(ppv, ptr::null_mut());
    }
    E_NOTIMPL
});

// ---- Entry #295: user32/kernel32/cfgmgr32/gdiplus desktop GUI exports ----

b2_abi_fn!(pub hle_register_power_setting_notification(
    h_recipient: *mut c_void,
    power_setting_guid: *const u8,
    flags: u32,
) -> *mut c_void {
    let _ = (power_setting_guid, flags);
    if h_recipient.is_null() {
        return ptr::null_mut();
    }
    let id = NEXT_POWER_HANDLE.fetch_add(1, Ordering::Relaxed);
    power_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id);
    id as *mut c_void
});

b2_abi_fn!(pub hle_unregister_power_setting_notification(
    handle: *mut c_void,
) -> i32 {
    if handle.is_null() {
        return 0;
    }
    let removed = power_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(handle as usize));
    i32::from(removed)
});

b2_abi_fn!(pub hle_call_window_proc_a(
    lp_prev_wnd_func: usize,
    h_wnd: *mut c_void,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    if lp_prev_wnd_func < MIN_VALID_GUEST_PTR {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    type WndProcFn = unsafe extern "win64" fn(*mut c_void, u32, usize, isize) -> isize;
    #[cfg(not(target_arch = "x86_64"))]
    type WndProcFn = unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize;
    let proc_fn: WndProcFn = std::mem::transmute(lp_prev_wnd_func);
    proc_fn(h_wnd, msg, w_param, l_param)
});

b2_abi_fn!(pub hle_get_long_path_name_a(
    lpsz_short_path: *const u8,
    lpsz_long_path: *mut u8,
    cch_buffer: u32,
) -> u32 {
    if !is_valid_ptr(lpsz_short_path) {
        return 0;
    }
    let mut len = 0usize;
    while len < 4096 && *lpsz_short_path.add(len) != 0 {
        len += 1;
    }
    let needed = (len + 1) as u32;
    if cch_buffer < needed || !is_valid_mut_ptr(lpsz_long_path) {
        return needed;
    }
    ptr::copy_nonoverlapping(lpsz_short_path, lpsz_long_path, len);
    *lpsz_long_path.add(len) = 0;
    len as u32
});

b2_abi_fn!(pub hle_cm_get_device_id_size(
    pul_len: *mut u32,
    dn_dev_inst: u32,
    ul_flags: u32,
) -> u32 {
    let _ = (dn_dev_inst, ul_flags);
    if !is_valid_mut_ptr(pul_len) {
        return 0x0000_0003; // CR_INVALID_POINTER
    }
    ptr::write_unaligned(pul_len, 0);
    0 // CR_SUCCESS
});

b2_abi_fn!(pub hle_gdiplus_startup(
    token: *mut usize,
    input: *const c_void,
    output: *mut c_void,
) -> i32 {
    let _ = (input, output);
    if !is_valid_mut_ptr(token) {
        return 2; // GpStatus::InvalidParameter
    }
    ptr::write_unaligned(token, 0x6764_6970);
    0 // GpStatus::Ok
});

b2_abi_fn!(pub hle_gdiplus_shutdown(token: usize) -> () {
    let _ = token;
});

b2_abi_fn!(pub hle_gdip_create_bitmap_from_stream(
    stream: *mut c_void,
    bitmap: *mut *mut c_void,
) -> i32 {
    let _ = stream;
    if is_valid_mut_ptr(bitmap) {
        ptr::write_unaligned(bitmap, ptr::null_mut());
    }
    10 // GpStatus::NotImplemented
});

b2_abi_fn!(pub hle_gdip_get_image_thumbnail(
    image: *mut c_void,
    thumb_width: u32,
    thumb_height: u32,
    thumb_image: *mut *mut c_void,
    callback: usize,
    callback_data: *mut c_void,
) -> i32 {
    let _ = (image, thumb_width, thumb_height, callback, callback_data);
    if is_valid_mut_ptr(thumb_image) {
        ptr::write_unaligned(thumb_image, ptr::null_mut());
    }
    10 // GpStatus::NotImplemented
});

b2_abi_fn!(pub hle_gdip_dispose_image(image: *mut c_void) -> i32 {
    let _ = image;
    0 // GpStatus::Ok
});

b2_abi_fn!(pub hle_gdip_create_hbitmap_from_bitmap(
    bitmap: *mut c_void,
    hbm_return: *mut *mut c_void,
    background: u32,
) -> i32 {
    let _ = (bitmap, background);
    if is_valid_mut_ptr(hbm_return) {
        ptr::write_unaligned(hbm_return, ptr::null_mut());
    }
    10 // GpStatus::NotImplemented
});

// ---- Additional Entry #295 Win64 GUI exports (cyberapi, quiet-md, wake, ghostex, elyterminal, elegant_clipboard) ----

b2_abi_fn!(pub hle_winhttp_get_proxy_for_url(
    h_session: *mut c_void,
    lpcwsz_url: *const u16,
    p_auto_proxy_options: *const c_void,
    p_proxy_info: *mut c_void,
) -> i32 {
    let _ = (h_session, lpcwsz_url, p_auto_proxy_options);
    if is_valid_mut_ptr(p_proxy_info) {
        // WINHTTP_PROXY_INFO: dwAccessType = WINHTTP_ACCESS_TYPE_NO_PROXY (1), null pointers
        let out = p_proxy_info.cast::<u64>();
        ptr::write_unaligned(out, 1);
        ptr::write_unaligned(out.add(1), 0);
        ptr::write_unaligned(out.add(2), 0);
    }
    1
});

b2_abi_fn!(pub hle_il_free(pidl: *mut c_void) -> () {
    let _ = pidl;
});

b2_abi_fn!(pub hle_reg_set_value_w(
    h_key: *mut c_void,
    lp_sub_key: *const u16,
    dw_type: u32,
    lp_data: *const u16,
    cb_data: u32,
) -> u32 {
    let _ = (h_key, lp_sub_key, dw_type, lp_data, cb_data);
    ERROR_SUCCESS
});

b2_abi_fn!(pub hle_discard_virtual_memory(
    virtual_address: *mut c_void,
    size: usize,
) -> u32 {
    let _ = (virtual_address, size);
    ERROR_SUCCESS
});

b2_abi_fn!(pub hle_co_register_class_object(
    rclsid: *const u8,
    p_unk: *mut c_void,
    dw_cls_context: u32,
    flags: u32,
    lpdw_register: *mut u32,
) -> i32 {
    let _ = (rclsid, p_unk, dw_cls_context, flags);
    if !is_valid_mut_ptr(lpdw_register) {
        return E_POINTER;
    }
    let id = NEXT_POWER_HANDLE.fetch_add(1, Ordering::Relaxed) as u32;
    ptr::write_unaligned(lpdw_register, id);
    S_OK
});

b2_abi_fn!(pub hle_get_window_info(
    h_wnd: *mut c_void,
    pwi: *mut c_void,
) -> i32 {
    let _ = h_wnd;
    if !is_valid_mut_ptr(pwi) {
        return 0;
    }
    // WINDOWINFO is 60 bytes on Win64.
    let bytes = std::slice::from_raw_parts_mut(pwi.cast::<u8>(), 60);
    bytes.fill(0);
    bytes[0..4].copy_from_slice(&60u32.to_le_bytes()); // cbSize
    // rcWindow & rcClient default to 1280x720
    bytes[12..16].copy_from_slice(&1280i32.to_le_bytes());
    bytes[16..20].copy_from_slice(&720i32.to_le_bytes());
    bytes[28..32].copy_from_slice(&1280i32.to_le_bytes());
    bytes[32..36].copy_from_slice(&720i32.to_le_bytes());
    1
});

b2_abi_fn!(pub hle_translate_accelerator_w(
    h_wnd: *mut c_void,
    h_acc_table: *mut c_void,
    lp_msg: *const c_void,
) -> i32 {
    let _ = (h_wnd, h_acc_table, lp_msg);
    0
});

b2_abi_fn!(pub hle_get_awareness_from_dpi_awareness_context(value: isize) -> i32 {
    let _ = value;
    2 // DPI_AWARENESS_PER_MONITOR_AWARE
});

b2_abi_fn!(pub hle_get_thread_dpi_awareness_context() -> isize {
    -4 // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
});

b2_abi_fn!(pub hle_set_thread_dpi_awareness_context(dpi_context: isize) -> isize {
    let _ = dpi_context;
    -4 // previous context: DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
});

b2_abi_fn!(pub hle_get_icon_info(
    h_icon: *mut c_void,
    p_icon_info: *mut c_void,
) -> i32 {
    let _ = h_icon;
    if !is_valid_mut_ptr(p_icon_info) {
        return 0;
    }
    // ICONINFO is 32 bytes on Win64.
    let bytes = std::slice::from_raw_parts_mut(p_icon_info.cast::<u8>(), 32);
    bytes.fill(0);
    bytes[0..4].copy_from_slice(&1i32.to_le_bytes()); // fIcon = TRUE
    1
});

b2_abi_fn!(pub hle_get_last_input_info(plii: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(plii) {
        return 0;
    }
    let cb = ptr::read_unaligned(plii.cast::<u32>());
    if cb < 8 {
        return 0;
    }
    ptr::write_unaligned(plii.cast::<u8>().add(4).cast::<u32>(), 0);
    1
});

b2_abi_fn!(pub hle_get_caret_blink_time() -> u32 {
    530
});

b2_abi_fn!(pub hle_get_gui_thread_info(id_thread: u32, pgui: *mut c_void) -> i32 {
    let _ = id_thread;
    if !is_valid_mut_ptr(pgui) {
        return 0;
    }
    let cb = ptr::read_unaligned(pgui.cast::<u32>());
    if cb < 4 {
        return 0;
    }
    let len = (cb as usize).min(72);
    let bytes = std::slice::from_raw_parts_mut(pgui.cast::<u8>(), len);
    bytes[4..].fill(0);
    1
});

b2_abi_fn!(pub hle_get_capture() -> *mut c_void {
    ptr::null_mut()
});

b2_abi_fn!(pub hle_get_top_window(h_wnd: *mut c_void) -> *mut c_void {
    let _ = h_wnd;
    ptr::null_mut()
});

b2_abi_fn!(pub hle_set_token_information(
    token_handle: *mut c_void,
    info_class: u32,
    info: *const c_void,
    info_len: u32,
) -> i32 {
    let _ = (token_handle, info_class, info, info_len);
    1
});

b2_abi_fn!(pub hle_get_current_package_family_name(
    length: *mut u32,
    name: *mut u16,
) -> i32 {
    let _ = (length, name);
    15700 // APPMODEL_ERROR_NO_PACKAGE
});

b2_abi_fn!(pub hle_get_current_package_path(
    length: *mut u32,
    path: *mut u16,
) -> i32 {
    let _ = (length, path);
    15700 // APPMODEL_ERROR_NO_PACKAGE
});

b2_abi_fn!(pub hle_d3dkmt_open_adapter_from_luid(desc: *mut c_void) -> i32 {
    let _ = desc;
    0xC000_0001u32 as i32 // STATUS_UNSUCCESSFUL
});

b2_abi_fn!(pub hle_d3dkmt_close_adapter(desc: *const c_void) -> i32 {
    let _ = desc;
    0 // STATUS_SUCCESS
});

b2_abi_fn!(pub hle_d3dkmt_query_adapter_info(desc: *mut c_void) -> i32 {
    let _ = desc;
    0xC000_00BBu32 as i32 // STATUS_NOT_SUPPORTED
});

b2_abi_fn!(pub hle_sh_query_user_notification_state(pquns: *mut i32) -> i32 {
    if !is_valid_mut_ptr(pquns) {
        return E_POINTER;
    }
    ptr::write_unaligned(pquns, 5); // QUNS_ACCEPTS_NOTIFICATIONS
    S_OK
});

b2_abi_fn!(pub hle_play_sound_w(
    psz_sound: *const u16,
    hmod: *mut c_void,
    fdw_sound: u32,
) -> i32 {
    let _ = (hmod, fdw_sound);
    i32::from(psz_sound.is_null())
});

b2_abi_fn!(pub hle_getenv_s(
    p_return_value: *mut usize,
    buffer: *mut u8,
    number_of_elements: usize,
    varname: *const u8,
) -> i32 {
    let _ = varname;
    if is_valid_mut_ptr(p_return_value) {
        ptr::write_unaligned(p_return_value, 0);
    }
    if is_valid_mut_ptr(buffer) && number_of_elements > 0 {
        ptr::write_unaligned(buffer, 0);
    }
    0
});

b2_abi_fn!(pub hle_vk_key_scan_ex_w(ch: u16, dwhkl: *mut c_void) -> i16 {
    let _ = dwhkl;
    let c = char::from_u32(u32::from(ch)).unwrap_or('\0');
    if c.is_ascii_lowercase() {
        return c.to_ascii_uppercase() as i16;
    }
    if c.is_ascii_uppercase() {
        return (c as i16) | 0x0100;
    }
    if c.is_ascii_digit() || matches!(c, ' ' | '\r' | '\t' | '\x08') {
        return c as i16;
    }
    -1
});

b2_abi_fn!(pub hle_expm1f(x: f32) -> f32 {
    x.exp_m1()
});

b2_abi_fn!(pub hle_get_caret_pos(lp_point: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(lp_point) {
        return 0;
    }
    ptr::write_bytes(lp_point.cast::<u8>(), 0, 8);
    1
});

b2_abi_fn!(pub hle_set_win_event_hook(
    event_min: u32,
    event_max: u32,
    hmod_dll: *mut c_void,
    pfn_proc: *mut c_void,
    id_process: u32,
    id_thread: u32,
    dw_flags: u32,
) -> *mut c_void {
    let _ = (
        event_min,
        event_max,
        hmod_dll,
        pfn_proc,
        id_process,
        id_thread,
        dw_flags,
    );
    ptr::null_mut()
});

b2_abi_fn!(pub hle_unhook_win_event(h_hook: *mut c_void) -> i32 {
    let _ = h_hook;
    1
});

b2_abi_fn!(pub hle_wnet_get_connection_w(
    lp_local_name: *const u16,
    lp_remote_name: *mut u16,
    lpn_length: *mut u32,
) -> u32 {
    let _ = (lp_local_name, lp_remote_name, lpn_length);
    2250 // ERROR_NOT_CONNECTED
});

b2_abi_fn!(pub hle_update_layered_window(
    h_wnd: *mut c_void,
    hdc_dst: *mut c_void,
    ppt_dst: *const c_void,
    p_size: *const c_void,
    hdc_src: *mut c_void,
    ppt_src: *const c_void,
    cr_key: u32,
    p_blend: *const c_void,
    dw_flags: u32,
) -> i32 {
    let _ = (
        h_wnd, hdc_dst, ppt_dst, p_size, hdc_src, ppt_src, cr_key, p_blend, dw_flags,
    );
    1
});

b2_abi_fn!(pub hle_is_hung_app_window(h_wnd: *mut c_void) -> i32 {
    let _ = h_wnd;
    0
});

b2_abi_fn!(pub hle_k32_empty_working_set(h_process: *mut c_void) -> i32 {
    let _ = h_process;
    1
});

b2_abi_fn!(pub hle_hung_window_from_ghost_window(h_wnd_ghost: *mut c_void) -> *mut c_void {
    h_wnd_ghost
});

b2_abi_fn!(pub hle_query_unbiased_interrupt_time(out_time: *mut u64) -> i32 {
    if !is_valid_mut_ptr(out_time) {
        return 0;
    }
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let elapsed_100ns = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos()
        / 100;
    ptr::write_unaligned(out_time, elapsed_100ns as u64);
    1
});

b2_abi_fn!(pub hle_query_interrupt_time(out_time: *mut u64) -> () {
    if !is_valid_mut_ptr(out_time) {
        return;
    }
    let _ = hle_query_unbiased_interrupt_time(out_time);
});

b2_abi_fn!(pub hle_set_process_valid_call_targets(
    h_process: *mut c_void,
    virtual_address: *mut c_void,
    region_size: usize,
    number_of_offsets: u32,
    offset_information: *mut c_void,
) -> i32 {
    let _ = (
        h_process,
        virtual_address,
        region_size,
        number_of_offsets,
        offset_information,
    );
    1
});

b2_abi_fn!(pub hle_sh_do_drag_drop(
    h_wnd: *mut c_void,
    pdtobj: *mut c_void,
    pdsrc: *mut c_void,
    dw_okeffect: u32,
    pdw_effect: *mut u32,
) -> i32 {
    let _ = (h_wnd, pdtobj, pdsrc, dw_okeffect);
    if is_valid_mut_ptr(pdw_effect) {
        ptr::write_unaligned(pdw_effect, 0);
    }
    0x0004_0101 // DRAGDROP_S_CANCEL
});

b2_abi_fn!(pub hle_sh_create_data_object(
    pidl_folder: *const c_void,
    cidl: u32,
    apidl: *const *const c_void,
    pdt_inner: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    let _ = (pidl_folder, cidl, apidl, pdt_inner, riid);
    if is_valid_mut_ptr(ppv) {
        ptr::write_unaligned(ppv, ptr::null_mut());
    }
    E_NOTIMPL
});

b2_abi_fn!(pub hle_get_window_rgn(h_wnd: *mut c_void, hrgn: *mut c_void) -> i32 {
    let _ = (h_wnd, hrgn);
    0 // ERROR (no region)
});

b2_abi_fn!(pub hle_pt_in_region(hrgn: *mut c_void, x: i32, y: i32) -> i32 {
    let _ = (hrgn, x, y);
    0
});

b2_abi_fn!(pub hle_hit_test_theme_background(
    h_theme: *mut c_void,
    hdc: *mut c_void,
    i_part_id: i32,
    i_state_id: i32,
    dw_options: u32,
    p_rect: *const c_void,
    hrgn: *mut c_void,
    pt_test: u64,
    pw_hit_test_code: *mut u16,
) -> i32 {
    let _ = (h_theme, hdc, i_part_id, i_state_id, dw_options, p_rect, hrgn, pt_test);
    if is_valid_mut_ptr(pw_hit_test_code) {
        ptr::write_unaligned(pw_hit_test_code, 0); // HTNOWHERE
    }
    S_OK
});

#[must_use]
pub fn classify_export(canonical_dll: &str, name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr = match (canonical.as_str(), sym_name) {
        ("kernel32.dll" | "kernelbase.dll", "SetProcessInformation") => {
            hle_set_process_information as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcessInformation") => {
            hle_get_process_information as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SignalObjectAndWait") => {
            hle_signal_object_and_wait as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateThreadpoolWait") => {
            hle_create_threadpool_wait as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadpoolWait") => {
            hle_set_threadpool_wait as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CloseThreadpoolWait") => {
            hle_close_threadpool_wait as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateThreadpoolTimer") => {
            hle_create_threadpool_timer as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadpoolTimer") => {
            hle_set_threadpool_timer as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WaitForThreadpoolTimerCallbacks") => {
            hle_wait_for_threadpool_timer_callbacks as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CloseThreadpoolTimer") => {
            hle_close_threadpool_timer as *const () as usize
        }
        ("advapi32.dll", "RegDeleteKeyValueW") => hle_reg_delete_key_value_w as *const () as usize,
        ("shell32.dll", "SHGetStockIconInfo") => hle_sh_get_stock_icon_info as *const () as usize,
        ("wtsapi32.dll", "WTSRegisterSessionNotification") => {
            hle_wts_register_session_notification as *const () as usize
        }
        ("wtsapi32.dll", "WTSUnRegisterSessionNotification") => {
            hle_wts_unregister_session_notification as *const () as usize
        }
        ("powrprof.dll", "PowerRegisterSuspendResumeNotification") => {
            hle_power_register_suspend_resume_notification as *const () as usize
        }
        ("powrprof.dll", "PowerUnregisterSuspendResumeNotification") => {
            hle_power_unregister_suspend_resume_notification as *const () as usize
        }
        ("powrprof.dll", "PowerSettingRegisterNotification") => {
            hle_power_setting_register_notification as *const () as usize
        }
        ("powrprof.dll", "PowerSettingUnregisterNotification") => {
            hle_power_setting_unregister_notification as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "StringFromIID") => hle_string_from_iid as *const () as usize,
        ("user32.dll", "GetSysColor") => hle_get_sys_color as *const () as usize,
        ("user32.dll", "EnumThreadWindows") => hle_enum_thread_windows as *const () as usize,
        ("user32.dll", "GetPhysicalCursorPos") => hle_get_physical_cursor_pos as *const () as usize,
        ("user32.dll", "WindowFromPhysicalPoint") => {
            hle_window_from_physical_point as *const () as usize
        }
        ("msimg32.dll", "AlphaBlend") => hle_alpha_blend as *const () as usize,
        ("mmdevapi.dll", "ActivateAudioInterfaceAsync") => {
            hle_activate_audio_interface_async as *const () as usize
        }
        ("d3d11.dll", "D3D11CreateDevice") => hle_d3d11_create_device as *const () as usize,
        ("d3d11.dll", "D3D11CreateDeviceAndSwapChain") => {
            hle_d3d11_create_device_and_swap_chain as *const () as usize
        }
        ("wintrust.dll", "CryptCATAdminCalcHashFromFileHandle2") => {
            hle_crypt_cat_admin_calc_hash_from_file_handle2 as *const () as usize
        }
        ("winspool.drv.dll", "OpenPrinterW") => hle_open_printer_w as *const () as usize,
        ("winspool.drv.dll", "ClosePrinter") => hle_close_printer as *const () as usize,
        ("winspool.drv.dll", "GetDefaultPrinterW") => {
            hle_get_default_printer_w as *const () as usize
        }
        ("winspool.drv.dll", "EnumPrintersW") => hle_enum_printers_w as *const () as usize,
        ("winspool.drv.dll", "DocumentPropertiesW") => {
            hle_document_properties_w as *const () as usize
        }
        ("winspool.drv.dll", "FindFirstPrinterChangeNotification") => {
            hle_find_first_printer_change_notification as *const () as usize
        }
        ("winspool.drv.dll", "FindNextPrinterChangeNotification") => {
            hle_find_next_printer_change_notification as *const () as usize
        }
        ("winspool.drv.dll", "FindClosePrinterChangeNotification") => {
            hle_find_close_printer_change_notification as *const () as usize
        }
        ("winspool.drv.dll", "FreePrinterNotifyInfo") => {
            hle_free_printer_notify_info as *const () as usize
        }
        ("winspool.drv.dll", "GetJobW") => hle_get_job_w as *const () as usize,
        ("prntvpt.dll", "PTOpenProvider") => hle_pt_open_provider as *const () as usize,
        ("prntvpt.dll", "PTCloseProvider") => hle_pt_close_provider as *const () as usize,
        ("prntvpt.dll", "PTGetPrintCapabilities") => {
            hle_pt_get_print_capabilities as *const () as usize
        }
        ("prntvpt.dll", "PTConvertDevModeToPrintTicket") => {
            hle_pt_convert_dev_mode_to_print_ticket as *const () as usize
        }
        ("prntvpt.dll", "PTConvertPrintTicketToDevMode") => {
            hle_pt_convert_print_ticket_to_dev_mode as *const () as usize
        }
        ("prntvpt.dll", "PTMergeAndValidatePrintTicket") => {
            hle_pt_merge_and_validate_print_ticket as *const () as usize
        }
        ("prntvpt.dll", "PTReleaseMemory") => hle_pt_release_memory as *const () as usize,
        ("windows.data.pdf.dll", "PdfCreateRenderer") => {
            hle_pdf_create_renderer as *const () as usize
        }
        ("shcore.dll", "CreateRandomAccessStreamOnFile") => {
            hle_create_random_access_stream_on_file as *const () as usize
        }
        ("shcore.dll", "CreateStreamOverRandomAccessStream") => {
            hle_create_stream_over_random_access_stream as *const () as usize
        }
        ("user32.dll", "RegisterPowerSettingNotification") => {
            hle_register_power_setting_notification as *const () as usize
        }
        ("user32.dll", "UnregisterPowerSettingNotification") => {
            hle_unregister_power_setting_notification as *const () as usize
        }
        ("user32.dll", "CallWindowProcA") => hle_call_window_proc_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetLongPathNameA") => {
            hle_get_long_path_name_a as *const () as usize
        }
        ("cfgmgr32.dll", "CM_Get_Device_ID_Size") => {
            hle_cm_get_device_id_size as *const () as usize
        }
        ("gdiplus.dll", "GdiplusStartup") => hle_gdiplus_startup as *const () as usize,
        ("gdiplus.dll", "GdiplusShutdown") => hle_gdiplus_shutdown as *const () as usize,
        ("gdiplus.dll", "GdipCreateBitmapFromStream") => {
            hle_gdip_create_bitmap_from_stream as *const () as usize
        }
        ("gdiplus.dll", "GdipGetImageThumbnail") => {
            hle_gdip_get_image_thumbnail as *const () as usize
        }
        ("gdiplus.dll", "GdipDisposeImage") => hle_gdip_dispose_image as *const () as usize,
        ("gdiplus.dll", "GdipCreateHBITMAPFromBitmap") => {
            hle_gdip_create_hbitmap_from_bitmap as *const () as usize
        }
        ("winhttp.dll", "WinHttpGetProxyForUrl") => {
            hle_winhttp_get_proxy_for_url as *const () as usize
        }
        ("shell32.dll", "ILFree") => hle_il_free as *const () as usize,
        ("advapi32.dll", "RegSetValueW") => hle_reg_set_value_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "DiscardVirtualMemory") => {
            hle_discard_virtual_memory as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoRegisterClassObject") => {
            hle_co_register_class_object as *const () as usize
        }
        ("user32.dll", "GetWindowInfo") => hle_get_window_info as *const () as usize,
        ("user32.dll", "TranslateAcceleratorW") => {
            hle_translate_accelerator_w as *const () as usize
        }
        ("user32.dll", "GetAwarenessFromDpiAwarenessContext") => {
            hle_get_awareness_from_dpi_awareness_context as *const () as usize
        }
        ("user32.dll", "GetThreadDpiAwarenessContext") => {
            hle_get_thread_dpi_awareness_context as *const () as usize
        }
        ("user32.dll", "SetThreadDpiAwarenessContext") => {
            hle_set_thread_dpi_awareness_context as *const () as usize
        }
        ("user32.dll", "GetIconInfo") => hle_get_icon_info as *const () as usize,
        ("user32.dll", "GetLastInputInfo") => hle_get_last_input_info as *const () as usize,
        ("user32.dll", "GetCaretBlinkTime") => hle_get_caret_blink_time as *const () as usize,
        ("user32.dll", "GetGUIThreadInfo") => hle_get_gui_thread_info as *const () as usize,
        ("user32.dll", "GetCapture") => hle_get_capture as *const () as usize,
        ("user32.dll", "GetTopWindow") => hle_get_top_window as *const () as usize,
        ("advapi32.dll", "SetTokenInformation") => hle_set_token_information as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentPackageFamilyName") => {
            hle_get_current_package_family_name as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentPackagePath") => {
            hle_get_current_package_path as *const () as usize
        }
        ("gdi32.dll", "D3DKMTOpenAdapterFromLuid") => {
            hle_d3dkmt_open_adapter_from_luid as *const () as usize
        }
        ("gdi32.dll", "D3DKMTCloseAdapter") => hle_d3dkmt_close_adapter as *const () as usize,
        ("gdi32.dll", "D3DKMTQueryAdapterInfo") => {
            hle_d3dkmt_query_adapter_info as *const () as usize
        }
        ("shell32.dll", "SHQueryUserNotificationState") => {
            hle_sh_query_user_notification_state as *const () as usize
        }
        ("winmm.dll", "PlaySoundW") => hle_play_sound_w as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "getenv_s") => hle_getenv_s as *const () as usize,
        ("user32.dll", "VkKeyScanExW") => hle_vk_key_scan_ex_w as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "expm1f") => hle_expm1f as *const () as usize,
        ("user32.dll", "GetCaretPos") => hle_get_caret_pos as *const () as usize,
        ("user32.dll", "SetWinEventHook") => hle_set_win_event_hook as *const () as usize,
        ("user32.dll", "UnhookWinEvent") => hle_unhook_win_event as *const () as usize,
        ("mpr.dll", "WNetGetConnectionW") => hle_wnet_get_connection_w as *const () as usize,
        ("user32.dll", "UpdateLayeredWindow") => hle_update_layered_window as *const () as usize,
        ("user32.dll", "IsHungAppWindow") => hle_is_hung_app_window as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "K32EmptyWorkingSet") => {
            hle_k32_empty_working_set as *const () as usize
        }
        ("user32.dll", "HungWindowFromGhostWindow") => {
            hle_hung_window_from_ghost_window as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryUnbiasedInterruptTime") => {
            hle_query_unbiased_interrupt_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryInterruptTime") => {
            hle_query_interrupt_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetProcessValidCallTargets") => {
            hle_set_process_valid_call_targets as *const () as usize
        }
        ("shell32.dll", "SHDoDragDrop") => hle_sh_do_drag_drop as *const () as usize,
        ("shell32.dll", "SHCreateDataObject") => hle_sh_create_data_object as *const () as usize,
        ("user32.dll", "GetWindowRgn") => hle_get_window_rgn as *const () as usize,
        ("gdi32.dll", "PtInRegion") => hle_pt_in_region as *const () as usize,
        ("uxtheme.dll", "HitTestThemeBackground") => {
            hle_hit_test_theme_background as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::ole32::hle_co_task_mem_free;

    #[test]
    fn batch2_exports_classify_and_behave_safely() {
        let pairs = [
            ("kernel32.dll", "SetProcessInformation"),
            ("kernel32.dll", "GetProcessInformation"),
            ("kernel32.dll", "SignalObjectAndWait"),
            ("kernel32.dll", "CreateThreadpoolWait"),
            ("kernel32.dll", "SetThreadpoolWait"),
            ("kernel32.dll", "CloseThreadpoolWait"),
            ("kernel32.dll", "CreateThreadpoolTimer"),
            ("kernel32.dll", "SetThreadpoolTimer"),
            ("kernel32.dll", "WaitForThreadpoolTimerCallbacks"),
            ("kernel32.dll", "CloseThreadpoolTimer"),
            ("advapi32.dll", "RegDeleteKeyValueW"),
            ("shell32.dll", "SHGetStockIconInfo"),
            ("wtsapi32.dll", "WTSRegisterSessionNotification"),
            ("wtsapi32.dll", "WTSUnRegisterSessionNotification"),
            ("powrprof.dll", "PowerRegisterSuspendResumeNotification"),
            ("powrprof.dll", "PowerUnregisterSuspendResumeNotification"),
            ("powrprof.dll", "PowerSettingRegisterNotification"),
            ("powrprof.dll", "PowerSettingUnregisterNotification"),
            ("ole32.dll", "StringFromIID"),
            ("user32.dll", "GetSysColor"),
            ("user32.dll", "EnumThreadWindows"),
            ("user32.dll", "GetPhysicalCursorPos"),
            ("user32.dll", "WindowFromPhysicalPoint"),
            ("msimg32.dll", "AlphaBlend"),
            ("mmdevapi.dll", "ActivateAudioInterfaceAsync"),
            ("d3d11.dll", "D3D11CreateDevice"),
            ("d3d11.dll", "D3D11CreateDeviceAndSwapChain"),
            ("wintrust.dll", "CryptCATAdminCalcHashFromFileHandle2"),
            ("winspool.drv", "OpenPrinterW"),
            ("winspool.drv", "ClosePrinter"),
            ("winspool.drv", "GetDefaultPrinterW"),
            ("winspool.drv", "EnumPrintersW"),
            ("winspool.drv", "DocumentPropertiesW"),
            ("winspool.drv", "FindFirstPrinterChangeNotification"),
            ("winspool.drv", "FindNextPrinterChangeNotification"),
            ("winspool.drv", "FindClosePrinterChangeNotification"),
            ("winspool.drv", "FreePrinterNotifyInfo"),
            ("winspool.drv", "GetJobW"),
            ("prntvpt.dll", "PTOpenProvider"),
            ("prntvpt.dll", "PTCloseProvider"),
            ("prntvpt.dll", "PTGetPrintCapabilities"),
            ("prntvpt.dll", "PTConvertDevModeToPrintTicket"),
            ("prntvpt.dll", "PTConvertPrintTicketToDevMode"),
            ("prntvpt.dll", "PTMergeAndValidatePrintTicket"),
            ("prntvpt.dll", "PTReleaseMemory"),
            ("windows.data.pdf.dll", "PdfCreateRenderer"),
            (
                "api-ms-win-shcore-stream-winrt-l1-1-0.dll",
                "CreateRandomAccessStreamOnFile",
            ),
            (
                "api-ms-win-shcore-stream-winrt-l1-1-0.dll",
                "CreateStreamOverRandomAccessStream",
            ),
            ("user32.dll", "RegisterPowerSettingNotification"),
            ("user32.dll", "UnregisterPowerSettingNotification"),
            ("user32.dll", "CallWindowProcA"),
            ("kernel32.dll", "GetLongPathNameA"),
            ("cfgmgr32.dll", "CM_Get_Device_ID_Size"),
            ("gdiplus.dll", "GdiplusStartup"),
            ("gdiplus.dll", "GdiplusShutdown"),
            ("gdiplus.dll", "GdipCreateBitmapFromStream"),
            ("gdiplus.dll", "GdipGetImageThumbnail"),
            ("gdiplus.dll", "GdipDisposeImage"),
            ("gdiplus.dll", "GdipCreateHBITMAPFromBitmap"),
            ("winhttp.dll", "WinHttpGetProxyForUrl"),
            ("shell32.dll", "ILFree"),
            ("advapi32.dll", "RegSetValueW"),
            ("kernel32.dll", "DiscardVirtualMemory"),
            ("ole32.dll", "CoRegisterClassObject"),
            ("user32.dll", "GetWindowInfo"),
            ("user32.dll", "TranslateAcceleratorW"),
            ("user32.dll", "GetAwarenessFromDpiAwarenessContext"),
            ("user32.dll", "GetThreadDpiAwarenessContext"),
            ("user32.dll", "SetThreadDpiAwarenessContext"),
            ("user32.dll", "GetIconInfo"),
            ("user32.dll", "GetLastInputInfo"),
            ("user32.dll", "GetCaretBlinkTime"),
            ("user32.dll", "GetGUIThreadInfo"),
            ("user32.dll", "GetCapture"),
            ("user32.dll", "GetTopWindow"),
            ("advapi32.dll", "SetTokenInformation"),
            ("kernel32.dll", "GetCurrentPackageFamilyName"),
            ("kernel32.dll", "GetCurrentPackagePath"),
            ("gdi32.dll", "D3DKMTOpenAdapterFromLuid"),
            ("gdi32.dll", "D3DKMTCloseAdapter"),
            ("gdi32.dll", "D3DKMTQueryAdapterInfo"),
            ("shell32.dll", "SHQueryUserNotificationState"),
            ("winmm.dll", "PlaySoundW"),
            ("ucrtbase.dll", "getenv_s"),
            ("user32.dll", "VkKeyScanExW"),
            ("ucrtbase.dll", "expm1f"),
            ("user32.dll", "GetCaretPos"),
            ("user32.dll", "SetWinEventHook"),
            ("user32.dll", "UnhookWinEvent"),
            ("mpr.dll", "WNetGetConnectionW"),
            ("user32.dll", "UpdateLayeredWindow"),
            ("user32.dll", "IsHungAppWindow"),
            ("kernel32.dll", "K32EmptyWorkingSet"),
            ("user32.dll", "HungWindowFromGhostWindow"),
            ("kernel32.dll", "QueryUnbiasedInterruptTime"),
            ("kernel32.dll", "QueryInterruptTime"),
            ("kernel32.dll", "SetProcessValidCallTargets"),
            ("shell32.dll", "SHDoDragDrop"),
            ("shell32.dll", "SHCreateDataObject"),
            ("user32.dll", "GetWindowRgn"),
            ("gdi32.dll", "PtInRegion"),
            ("uxtheme.dll", "HitTestThemeBackground"),
        ];
        for (dll, sym) in pairs {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "{dll}!{sym}"
            );
            assert!(lookup_export(dll, sym).is_some(), "{dll}!{sym}");
        }

        unsafe {
            let iid: [u8; 16] = [
                0x78, 0x56, 0x34, 0x12, 0xAB, 0xCD, 0xEF, 0x01, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                0x88, 0x99,
            ];
            let mut out: *mut u16 = ptr::null_mut();
            assert_eq!(hle_string_from_iid(iid.as_ptr(), &mut out), S_OK);
            assert!(!out.is_null());
            let mut len = 0;
            while *out.add(len) != 0 {
                len += 1;
            }
            let s = String::from_utf16_lossy(std::slice::from_raw_parts(out, len));
            assert_eq!(s, "{12345678-CDAB-01EF-2233-445566778899}");
            hle_co_task_mem_free(out.cast());

            assert_eq!(hle_get_sys_color(5), 0x00FF_FFFF);
            // Passing non-null adapter with D3D_DRIVER_TYPE_UNKNOWN(0) omitted returns E_INVALIDARG.
            assert_eq!(
                hle_d3d11_create_device(
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    0,
                    7,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                super::super::E_INVALIDARG
            );
            // Unsupported driver type (REFERENCE = 2) returns DXGI_ERROR_UNSUPPORTED.
            assert_eq!(
                hle_d3d11_create_device(
                    ptr::null_mut(),
                    2,
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    0,
                    7,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                DXGI_ERROR_UNSUPPORTED
            );

            let mut ph: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_power_register_suspend_resume_notification(2, 0x1000 as *mut c_void, &mut ph),
                ERROR_SUCCESS
            );
            assert!(!ph.is_null());
            assert_eq!(
                hle_power_unregister_suspend_resume_notification(ph),
                ERROR_SUCCESS
            );

            let tp_w =
                hle_create_threadpool_wait(0x2000 as *mut c_void, ptr::null_mut(), ptr::null_mut());
            assert!(!tp_w.is_null());
            hle_close_threadpool_wait(tp_w);

            let tp_t = hle_create_threadpool_timer(
                0x2000 as *mut c_void,
                ptr::null_mut(),
                ptr::null_mut(),
            );
            assert!(!tp_t.is_null());
            hle_close_threadpool_timer(tp_t);

            assert_eq!(
                hle_find_first_printer_change_notification(ptr::null_mut(), 0, 0, ptr::null_mut()),
                (-1isize) as *mut c_void
            );
            let mut change: u32 = 99;
            let mut notify_info: *mut c_void = 0x10000 as *mut c_void;
            assert_eq!(
                hle_find_next_printer_change_notification(
                    ptr::null_mut(),
                    &mut change,
                    ptr::null_mut(),
                    &mut notify_info
                ),
                0
            );
            assert_eq!(change, 0);
            assert!(notify_info.is_null());
            assert_eq!(
                hle_find_close_printer_change_notification((-1isize) as *mut c_void),
                0
            );
            assert_eq!(hle_free_printer_notify_info(ptr::null_mut()), 0);
            let mut needed: u32 = 42;
            assert_eq!(
                hle_get_job_w(ptr::null_mut(), 1, 1, ptr::null_mut(), 0, &mut needed),
                0
            );
            assert_eq!(needed, 0);
            let mut stream: *mut c_void = 0x10000 as *mut c_void;
            assert_eq!(
                hle_create_stream_over_random_access_stream(
                    ptr::null_mut(),
                    ptr::null(),
                    &mut stream
                ),
                E_NOTIMPL
            );
            assert!(stream.is_null());
        }
    }
}
