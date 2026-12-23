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

use super::default_os_ext;
use super::human_cpp_batch1::translate_accelerator_msg;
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
    // Win32 explicitly permits in-place conversion (`lpsz_short_path == lpsz_long_path`).
    ptr::copy(lpsz_short_path, lpsz_long_path, len);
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
    let _ = super::gdiplus_vec::try_dispose_image(image);
    let _ = super::gui_apps_batch10::try_dispose_gdip_bitmap(image);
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

b2_abi_fn!(pub hle_translate_accelerator_a(
    h_wnd: *mut c_void,
    h_acc_table: *mut c_void,
    lp_msg: *const c_void,
) -> i32 {
    unsafe { translate_accelerator_msg(h_wnd, h_acc_table, lp_msg, false) }
});

b2_abi_fn!(pub hle_translate_accelerator_w(
    h_wnd: *mut c_void,
    h_acc_table: *mut c_void,
    lp_msg: *const c_void,
) -> i32 {
    unsafe { translate_accelerator_msg(h_wnd, h_acc_table, lp_msg, true) }
});

b2_abi_fn!(pub hle_get_awareness_from_dpi_awareness_context(value: isize) -> i32 {
    match value {
        -1 | -5 => 0, // DPI_AWARENESS_UNAWARE
        -2 => 1,      // DPI_AWARENESS_SYSTEM_AWARE
        -3 | -4 => 2, // DPI_AWARENESS_PER_MONITOR_AWARE
        _ => default_os_ext().engine_ui.dpi_awareness().max(0),
    }
});

b2_abi_fn!(pub hle_get_thread_dpi_awareness_context() -> isize {
    default_os_ext().engine_ui.dpi_awareness_context()
});

b2_abi_fn!(pub hle_set_thread_dpi_awareness_context(dpi_context: isize) -> isize {
    default_os_ext()
        .engine_ui
        .set_dpi_awareness_context(dpi_context)
});

b2_abi_fn!(pub hle_is_valid_dpi_awareness_context(value: isize) -> i32 {
    i32::from((-5..=-1).contains(&value))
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

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-vkkeyscanexw
b2_abi_fn!(pub hle_vk_key_scan_ex_w(ch: u16, dwhkl: *mut c_void) -> i16 {
    default_os_ext()
        .godot_user32_final_a_m
        .vk_key_scan_ex(ch, dwhkl as usize)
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

// ---------------------------------------------------------------------------
// Entry #308: iced-cube-demo (PROPVARIANT/VARIANT), NyaTerm (Win32/OLE/WTS/SCM),
// and MIDI/display/APC helpers for desktop GUI apps.
// ---------------------------------------------------------------------------

const VT_EMPTY: u16 = 0;
const VT_NULL: u16 = 1;
const VT_I2: u16 = 2;
const VT_I4: u16 = 3;
const VT_R4: u16 = 4;
const VT_R8: u16 = 5;
const VT_BSTR: u16 = 8;
const VT_BOOL: u16 = 11;
const VT_I1: u16 = 16;
const VT_UI1: u16 = 17;
const VT_UI2: u16 = 18;
const VT_UI4: u16 = 19;
const VT_I8: u16 = 20;
const VT_UI8: u16 = 21;
const VT_INT: u16 = 22;
const VT_UINT: u16 = 23;
const VT_LPWSTR: u16 = 31;

#[cfg(test)]
const VARIANT_BOOL_TRUE: i16 = -1;
#[cfg(test)]
const VARIANT_BOOL_FALSE: i16 = 0;
const PROPVARIANT_SIZE: usize = 24;
const E_INVALIDARG_HR: i32 = 0x8007_0057u32 as i32;
const CLASS_E_CLASSNOTAVAILABLE: i32 = 0x8004_0111u32 as i32;
const CO_E_CLASSSTRING: i32 = 0x8004_01F3u32 as i32;
const TYPE_E_CANTLOADLIBRARY: i32 = 0x8002_9C4Au32 as i32;
const ERROR_SERVICE_DOES_NOT_EXIST: u32 = 1060;
const ERROR_NO_DATA_CODE: u32 = 232;
const MMSYSERR_NODRIVER: u32 = 6;
const MMSYSERR_BADDEVICEID: u32 = 2;
const ENUM_CURRENT_SETTINGS: u32 = 0xFFFF_FFFF;

fn set_last_error(code: u32) {
    super::default_os_ext()
        .godot_user32_batch6
        .set_last_error(code);
}

unsafe fn read_vt(p: *const c_void) -> u16 {
    ptr::read_unaligned(p.cast::<u16>())
}

unsafe fn pv_to_i64(p: *const c_void) -> Option<i64> {
    if !is_valid_ptr(p) {
        return None;
    }
    let data = p.cast::<u8>().add(8);
    match read_vt(p) {
        VT_EMPTY | VT_NULL => Some(0),
        VT_I1 => Some(i64::from(ptr::read_unaligned(data.cast::<i8>()))),
        VT_UI1 => Some(i64::from(ptr::read_unaligned(data))),
        VT_I2 => Some(i64::from(ptr::read_unaligned(data.cast::<i16>()))),
        VT_UI2 => Some(i64::from(ptr::read_unaligned(data.cast::<u16>()))),
        VT_I4 | VT_INT => Some(i64::from(ptr::read_unaligned(data.cast::<i32>()))),
        VT_UI4 | VT_UINT => Some(i64::from(ptr::read_unaligned(data.cast::<u32>()))),
        VT_I8 => Some(ptr::read_unaligned(data.cast::<i64>())),
        VT_UI8 => i64::try_from(ptr::read_unaligned(data.cast::<u64>())).ok(),
        VT_BOOL => Some(if ptr::read_unaligned(data.cast::<i16>()) != 0 {
            1
        } else {
            0
        }),
        VT_R4 => {
            let f = ptr::read_unaligned(data.cast::<f32>());
            if f.is_finite() {
                Some(f as i64)
            } else {
                None
            }
        }
        VT_R8 => {
            let f = ptr::read_unaligned(data.cast::<f64>());
            if f.is_finite() {
                Some(f as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

unsafe fn pv_to_u64(p: *const c_void) -> Option<u64> {
    if !is_valid_ptr(p) {
        return None;
    }
    let data = p.cast::<u8>().add(8);
    match read_vt(p) {
        VT_EMPTY | VT_NULL => Some(0),
        VT_UI8 => Some(ptr::read_unaligned(data.cast::<u64>())),
        _ => pv_to_i64(p).and_then(|v| u64::try_from(v).ok()),
    }
}

unsafe fn pv_to_f64(p: *const c_void) -> Option<f64> {
    if !is_valid_ptr(p) {
        return None;
    }
    let data = p.cast::<u8>().add(8);
    match read_vt(p) {
        VT_EMPTY | VT_NULL => Some(0.0),
        VT_R4 => Some(f64::from(ptr::read_unaligned(data.cast::<f32>()))),
        VT_R8 => Some(ptr::read_unaligned(data.cast::<f64>())),
        VT_UI8 => Some(ptr::read_unaligned(data.cast::<u64>()) as f64),
        _ => pv_to_i64(p).map(|v| v as f64),
    }
}

unsafe fn pv_write_empty(dst: *mut c_void) {
    ptr::write_bytes(dst.cast::<u8>(), 0, PROPVARIANT_SIZE);
}

unsafe fn read_utf16_slice_len(p: *const u16, max_units: usize) -> usize {
    let mut len = 0;
    while len < max_units && ptr::read_unaligned(p.add(len)) != 0 {
        len += 1;
    }
    len
}

b2_abi_fn!(pub hle_prop_variant_copy(dst: *mut c_void, src: *const c_void) -> i32 {
    if !is_valid_mut_ptr(dst) || !is_valid_ptr(src) {
        return E_INVALIDARG_HR;
    }
    let vt = read_vt(src);
    match vt {
        VT_EMPTY | VT_NULL | VT_I1 | VT_UI1 | VT_I2 | VT_UI2 | VT_I4 | VT_UI4 | VT_INT
        | VT_UINT | VT_I8 | VT_UI8 | VT_R4 | VT_R8 | VT_BOOL => {
            ptr::copy(src.cast::<u8>(), dst.cast::<u8>(), PROPVARIANT_SIZE);
            S_OK
        }
        VT_LPWSTR => {
            let s = ptr::read_unaligned(src.cast::<u8>().add(8).cast::<*const u16>());
            pv_write_empty(dst);
            if !is_valid_ptr(s) {
                return S_OK;
            }
            let len = read_utf16_slice_len(s, 65536);
            let byte_len = (len + 1) * 2;
            let buf = hle_co_task_mem_alloc(byte_len);
            if buf.is_null() {
                return E_FAIL;
            }
            ptr::copy_nonoverlapping(s.cast::<u8>(), buf.cast::<u8>(), len * 2);
            ptr::write_unaligned(buf.cast::<u16>().add(len), 0);
            ptr::write_unaligned(dst.cast::<u16>(), VT_LPWSTR);
            ptr::write_unaligned(dst.cast::<u8>().add(8).cast::<*mut c_void>(), buf);
            S_OK
        }
        VT_BSTR => {
            let s = ptr::read_unaligned(src.cast::<u8>().add(8).cast::<*const u16>());
            pv_write_empty(dst);
            if !is_valid_ptr(s) {
                return S_OK;
            }
            let len = read_utf16_slice_len(s, 65536);
            let byte_len = (len + 1) * 2;
            // Allocate BSTR-compatible buffer with 4-byte length prefix.
            let raw = hle_co_task_mem_alloc(4 + byte_len);
            if raw.is_null() {
                return E_FAIL;
            }
            ptr::write_unaligned(raw.cast::<u32>(), (len * 2) as u32);
            let str_ptr = raw.cast::<u8>().add(4);
            ptr::copy_nonoverlapping(s.cast::<u8>(), str_ptr, len * 2);
            ptr::write_unaligned(str_ptr.cast::<u16>().add(len), 0);
            ptr::write_unaligned(dst.cast::<u16>(), VT_BSTR);
            ptr::write_unaligned(dst.cast::<u8>().add(8).cast::<*mut u8>(), str_ptr);
            S_OK
        }
        _ => {
            pv_write_empty(dst);
            E_NOTIMPL
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_compare_ex(
    propvar1: *const c_void,
    propvar2: *const c_void,
    _unit: i32,
    _flags: i32,
) -> i32 {
    if !is_valid_ptr(propvar1) || !is_valid_ptr(propvar2) {
        return 0;
    }
    let vt1 = read_vt(propvar1);
    let vt2 = read_vt(propvar2);
    if vt1 == VT_EMPTY && vt2 == VT_EMPTY {
        return 0;
    }
    if vt1 == VT_EMPTY {
        return -1;
    }
    if vt2 == VT_EMPTY {
        return 1;
    }
    if let (Some(a), Some(b)) = (pv_to_f64(propvar1), pv_to_f64(propvar2)) {
        if a < b {
            return -1;
        }
        if a > b {
            return 1;
        }
        return 0;
    }
    0
});

b2_abi_fn!(pub hle_prop_variant_to_boolean(p: *const c_void, pf_ret: *mut i32) -> i32 {
    if !is_valid_mut_ptr(pf_ret) {
        return E_POINTER;
    }
    match pv_to_i64(p) {
        Some(v) => {
            ptr::write_unaligned(pf_ret, if v != 0 { 1 } else { 0 });
            S_OK
        }
        None => {
            ptr::write_unaligned(pf_ret, 0);
            E_INVALIDARG_HR
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_to_double(p: *const c_void, pdbl_ret: *mut f64) -> i32 {
    if !is_valid_mut_ptr(pdbl_ret) {
        return E_POINTER;
    }
    match pv_to_f64(p) {
        Some(v) => {
            ptr::write_unaligned(pdbl_ret, v);
            S_OK
        }
        None => {
            ptr::write_unaligned(pdbl_ret, 0.0);
            E_INVALIDARG_HR
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_to_int16(p: *const c_void, pi_ret: *mut i16) -> i32 {
    if !is_valid_mut_ptr(pi_ret) {
        return E_POINTER;
    }
    match pv_to_i64(p).and_then(|v| i16::try_from(v).ok()) {
        Some(v) => {
            ptr::write_unaligned(pi_ret, v);
            S_OK
        }
        None => {
            ptr::write_unaligned(pi_ret, 0);
            E_INVALIDARG_HR
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_to_int32(p: *const c_void, pl_ret: *mut i32) -> i32 {
    if !is_valid_mut_ptr(pl_ret) {
        return E_POINTER;
    }
    match pv_to_i64(p).and_then(|v| i32::try_from(v).ok()) {
        Some(v) => {
            ptr::write_unaligned(pl_ret, v);
            S_OK
        }
        None => {
            ptr::write_unaligned(pl_ret, 0);
            E_INVALIDARG_HR
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_to_int64(p: *const c_void, pll_ret: *mut i64) -> i32 {
    if !is_valid_mut_ptr(pll_ret) {
        return E_POINTER;
    }
    match pv_to_i64(p) {
        Some(v) => {
            ptr::write_unaligned(pll_ret, v);
            S_OK
        }
        None => {
            ptr::write_unaligned(pll_ret, 0);
            E_INVALIDARG_HR
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_to_uint16(p: *const c_void, pui_ret: *mut u16) -> i32 {
    if !is_valid_mut_ptr(pui_ret) {
        return E_POINTER;
    }
    match pv_to_u64(p).and_then(|v| u16::try_from(v).ok()) {
        Some(v) => {
            ptr::write_unaligned(pui_ret, v);
            S_OK
        }
        None => {
            ptr::write_unaligned(pui_ret, 0);
            E_INVALIDARG_HR
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_to_uint32(p: *const c_void, pul_ret: *mut u32) -> i32 {
    if !is_valid_mut_ptr(pul_ret) {
        return E_POINTER;
    }
    match pv_to_u64(p).and_then(|v| u32::try_from(v).ok()) {
        Some(v) => {
            ptr::write_unaligned(pul_ret, v);
            S_OK
        }
        None => {
            ptr::write_unaligned(pul_ret, 0);
            E_INVALIDARG_HR
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_to_uint64(p: *const c_void, pull_ret: *mut u64) -> i32 {
    if !is_valid_mut_ptr(pull_ret) {
        return E_POINTER;
    }
    match pv_to_u64(p) {
        Some(v) => {
            ptr::write_unaligned(pull_ret, v);
            S_OK
        }
        None => {
            ptr::write_unaligned(pull_ret, 0);
            E_INVALIDARG_HR
        }
    }
});

b2_abi_fn!(pub hle_prop_variant_to_variant(p_propvar: *const c_void, p_var: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(p_var) || !is_valid_ptr(p_propvar) {
        return E_INVALIDARG_HR;
    }
    let vt = read_vt(p_propvar);
    if vt == VT_LPWSTR {
        pv_write_empty(p_var);
        let s = ptr::read_unaligned(p_propvar.cast::<u8>().add(8).cast::<*const u16>());
        if !is_valid_ptr(s) {
            ptr::write_unaligned(p_var.cast::<u16>(), VT_EMPTY);
            return S_OK;
        }
        let len = read_utf16_slice_len(s, 65536);
        let raw = hle_co_task_mem_alloc(4 + (len + 1) * 2);
        if raw.is_null() {
            return E_FAIL;
        }
        ptr::write_unaligned(raw.cast::<u32>(), (len * 2) as u32);
        let str_ptr = raw.cast::<u8>().add(4);
        ptr::copy_nonoverlapping(s.cast::<u8>(), str_ptr, len * 2);
        ptr::write_unaligned(str_ptr.cast::<u16>().add(len), 0);
        ptr::write_unaligned(p_var.cast::<u16>(), VT_BSTR);
        ptr::write_unaligned(p_var.cast::<u8>().add(8).cast::<*mut u8>(), str_ptr);
        return S_OK;
    }
    hle_prop_variant_copy(p_var, p_propvar)
});

b2_abi_fn!(pub hle_variant_to_prop_variant(p_var: *const c_void, p_propvar: *mut c_void) -> i32 {
    hle_prop_variant_copy(p_propvar, p_var)
});

b2_abi_fn!(pub hle_lstrcmp_w(lp_string1: *const u16, lp_string2: *const u16) -> i32 {
    if !is_valid_ptr(lp_string1) && !is_valid_ptr(lp_string2) {
        return 0;
    }
    if !is_valid_ptr(lp_string1) {
        return -1;
    }
    if !is_valid_ptr(lp_string2) {
        return 1;
    }
    let mut i = 0usize;
    while i < 1_048_576 {
        let a = ptr::read_unaligned(lp_string1.add(i));
        let b = ptr::read_unaligned(lp_string2.add(i));
        if a != b {
            return if a < b { -1 } else { 1 };
        }
        if a == 0 {
            return 0;
        }
        i += 1;
    }
    0
});

b2_abi_fn!(pub hle_char_next_w(lpsz: *const u16) -> *const u16 {
    if !is_valid_ptr(lpsz) {
        return lpsz;
    }
    if ptr::read_unaligned(lpsz) == 0 {
        lpsz
    } else {
        lpsz.add(1)
    }
});

b2_abi_fn!(pub hle_load_type_lib(_sz_file: *const u16, pptlib: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(pptlib) {
        ptr::write_unaligned(pptlib, ptr::null_mut());
    }
    TYPE_E_CANTLOADLIBRARY
});

b2_abi_fn!(pub hle_load_reg_type_lib(
    _rguid: *const c_void,
    _w_ver_major: u16,
    _w_ver_minor: u16,
    _lcid: u32,
    pptlib: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(pptlib) {
        ptr::write_unaligned(pptlib, ptr::null_mut());
    }
    TYPE_E_CANTLOADLIBRARY
});

b2_abi_fn!(pub hle_ole_create_font_indirect(
    _lp_font_desc: *const c_void,
    _riid: *const c_void,
    lplpv_obj: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(lplpv_obj) {
        ptr::write_unaligned(lplpv_obj, ptr::null_mut());
    }
    E_NOTIMPL
});

b2_abi_fn!(pub hle_query_service_config_w(
    _h_service: *mut c_void,
    _lp_service_config: *mut c_void,
    _cb_buf_size: u32,
    pcb_bytes_needed: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_bytes_needed) {
        ptr::write_unaligned(pcb_bytes_needed, 0);
    }
    set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
    0
});

b2_abi_fn!(pub hle_query_service_config2_w(
    _h_service: *mut c_void,
    _dw_info_level: u32,
    _lp_buffer: *mut u8,
    _cb_buf_size: u32,
    pcb_bytes_needed: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcb_bytes_needed) {
        ptr::write_unaligned(pcb_bytes_needed, 0);
    }
    set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
    0
});

b2_abi_fn!(pub hle_start_service_w(
    _h_service: *mut c_void,
    _dw_num_service_args: u32,
    _lp_service_arg_vectors: *const *const u16,
) -> i32 {
    set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
    0
});

b2_abi_fn!(pub hle_change_service_config_w(
    _h_service: *mut c_void,
    _dw_service_type: u32,
    _dw_start_type: u32,
    _dw_error_control: u32,
    _lp_binary_path_name: *const u16,
    _lp_load_order_group: *const u16,
    _lpdw_tag_id: *mut u32,
    _lp_dependencies: *const u16,
    _lp_service_start_name: *const u16,
    _lp_password: *const u16,
    _lp_display_name: *const u16,
) -> i32 {
    set_last_error(ERROR_SERVICE_DOES_NOT_EXIST);
    0
});

b2_abi_fn!(pub hle_sh_create_std_enum_fmt_etc(
    _cfmt: u32,
    _afmt: *const c_void,
    ppenum_formatetc: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppenum_formatetc) {
        ptr::write_unaligned(ppenum_formatetc, ptr::null_mut());
    }
    E_NOTIMPL
});

b2_abi_fn!(pub hle_get_registered_raw_input_devices(
    p_raw_input_devices: *mut c_void,
    pui_num_devices: *mut u32,
    cb_size: u32,
) -> u32 {
    // SAFETY: The Win64 caller supplies a count pointer and an optional output array.
    unsafe {
        default_os_ext().engine_ui.get_registered_raw_input_devices(
            p_raw_input_devices,
            pui_num_devices,
            cb_size,
        )
    }
});

b2_abi_fn!(pub hle_clsid_from_prog_id(_lpsz_prog_id: *const u16, lpclsid: *mut u8) -> i32 {
    if is_valid_mut_ptr(lpclsid) {
        ptr::write_bytes(lpclsid, 0, 16);
    }
    CO_E_CLASSSTRING
});

b2_abi_fn!(pub hle_co_get_class_object(
    _rclsid: *const c_void,
    _dw_cls_context: u32,
    _pv_reserved: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        ptr::write_unaligned(ppv, ptr::null_mut());
    }
    CLASS_E_CLASSNOTAVAILABLE
});

b2_abi_fn!(pub hle_ole_set_clipboard(_p_data_obj: *mut c_void) -> i32 {
    S_OK
});

b2_abi_fn!(pub hle_ole_is_current_clipboard(_p_data_obj: *mut c_void) -> i32 {
    1 // S_FALSE
});

b2_abi_fn!(pub hle_ole_lock_running(_p_unknown: *mut c_void, _f_lock: i32, _f_last_unlock_closes: i32) -> i32 {
    S_OK
});

b2_abi_fn!(pub hle_wts_query_session_information_w(
    _h_server: *mut c_void,
    _session_id: u32,
    _wts_info_class: i32,
    pp_buffer: *mut *mut u16,
    p_bytes_returned: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pp_buffer) {
        ptr::write_unaligned(pp_buffer, ptr::null_mut());
    }
    if is_valid_mut_ptr(p_bytes_returned) {
        ptr::write_unaligned(p_bytes_returned, 0);
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b2_abi_fn!(pub hle_wts_enumerate_sessions_w(
    _h_server: *mut c_void,
    _reserved: u32,
    _version: u32,
    pp_session_info: *mut *mut c_void,
    p_count: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pp_session_info) {
        ptr::write_unaligned(pp_session_info, ptr::null_mut());
    }
    if is_valid_mut_ptr(p_count) {
        ptr::write_unaligned(p_count, 0);
    }
    set_last_error(ERROR_NOT_SUPPORTED);
    0
});

b2_abi_fn!(pub hle_wts_free_memory(_p_memory: *mut c_void) -> () {
    // No WTS heap buffers are ever handed out by this sandboxed HLE backend.
});

b2_abi_fn!(pub hle_get_ip_net_table(
    _ip_net_table: *mut c_void,
    size_pointer: *mut u32,
    _order: i32,
) -> u32 {
    if is_valid_mut_ptr(size_pointer) {
        ptr::write_unaligned(size_pointer, 0);
    }
    ERROR_NO_DATA_CODE
});

b2_abi_fn!(pub hle_queue_user_apc(_pfn_apc: *mut c_void, _h_thread: *mut c_void, _dw_data: usize) -> u32 {
    // Sandboxed no-op: do not inject arbitrary async callbacks into guest threads.
    1
});

b2_abi_fn!(pub hle_enum_display_settings_a(
    _lpsz_device_name: *const u8,
    i_mode_num: u32,
    lp_dev_mode: *mut u8,
) -> i32 {
    if i_mode_num != ENUM_CURRENT_SETTINGS && i_mode_num != 0 {
        return 0;
    }
    if !is_valid_mut_ptr(lp_dev_mode) {
        return 0;
    }
    // DEVMODEA header fields: dmSize (offset 36), dmFields (offset 40),
    // dmBitsPerPel (offset 104), dmPelsWidth (108), dmPelsHeight (112), dmDisplayFrequency (120).
    let dm_size = ptr::read_unaligned(lp_dev_mode.add(36).cast::<u16>()) as usize;
    if dm_size < 124 {
        ptr::write_unaligned(lp_dev_mode.add(36).cast::<u16>(), 124);
    }
    // DM_BITSPERPEL | DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY
    ptr::write_unaligned(lp_dev_mode.add(40).cast::<u32>(), 0x005C_0000);
    ptr::write_unaligned(lp_dev_mode.add(104).cast::<u32>(), 32);
    ptr::write_unaligned(lp_dev_mode.add(108).cast::<u32>(), 1920);
    ptr::write_unaligned(lp_dev_mode.add(112).cast::<u32>(), 1080);
    ptr::write_unaligned(lp_dev_mode.add(120).cast::<u32>(), 60);
    1
});

b2_abi_fn!(pub hle_midi_out_get_num_devs() -> u32 {
    0
});

b2_abi_fn!(pub hle_midi_out_get_dev_caps_w(_u_device_id: usize, _pmoc: *mut c_void, _cbmoc: u32) -> u32 {
    MMSYSERR_BADDEVICEID
});

b2_abi_fn!(pub hle_midi_out_open(
    phmo: *mut *mut c_void,
    _u_device_id: u32,
    _dw_callback: usize,
    _dw_instance: usize,
    _fdw_open: u32,
) -> u32 {
    if is_valid_mut_ptr(phmo) {
        ptr::write_unaligned(phmo, ptr::null_mut());
    }
    MMSYSERR_NODRIVER
});

b2_abi_fn!(pub hle_midi_out_prepare_header(_hmo: *mut c_void, _pmh: *mut c_void, _cbmh: u32) -> u32 {
    MMSYSERR_NODRIVER
});

b2_abi_fn!(pub hle_midi_out_unprepare_header(_hmo: *mut c_void, _pmh: *mut c_void, _cbmh: u32) -> u32 {
    MMSYSERR_NODRIVER
});

b2_abi_fn!(pub hle_midi_out_short_msg(_hmo: *mut c_void, _dw_msg: u32) -> u32 {
    MMSYSERR_NODRIVER
});

b2_abi_fn!(pub hle_midi_out_long_msg(_hmo: *mut c_void, _pmh: *mut c_void, _cbmh: u32) -> u32 {
    MMSYSERR_NODRIVER
});

b2_abi_fn!(pub hle_midi_out_reset(_hmo: *mut c_void) -> u32 {
    MMSYSERR_NODRIVER
});

b2_abi_fn!(pub hle_midi_out_close(_hmo: *mut c_void) -> u32 {
    MMSYSERR_NODRIVER
});

b2_abi_fn!(pub hle_prop_variant_to_string_alloc(
    p: *const c_void,
    ppsz_out: *mut *mut u16,
) -> i32 {
    if !is_valid_mut_ptr(ppsz_out) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppsz_out, ptr::null_mut());
    if !is_valid_ptr(p) {
        return E_INVALIDARG_HR;
    }
    let vt = read_vt(p);
    let owned: String = match vt {
        VT_EMPTY | VT_NULL => String::new(),
        VT_LPWSTR | VT_BSTR => {
            let s = ptr::read_unaligned(p.cast::<u8>().add(8).cast::<*const u16>());
            if !is_valid_ptr(s) {
                String::new()
            } else {
                let len = read_utf16_slice_len(s, 65536);
                let byte_len = (len + 1) * 2;
                let buf = hle_co_task_mem_alloc(byte_len);
                if buf.is_null() {
                    return E_FAIL;
                }
                ptr::copy_nonoverlapping(s.cast::<u8>(), buf.cast::<u8>(), len * 2);
                ptr::write_unaligned(buf.cast::<u16>().add(len), 0);
                ptr::write_unaligned(ppsz_out, buf.cast::<u16>());
                return S_OK;
            }
        }
        _ => match pv_to_i64(p) {
            Some(v) => v.to_string(),
            None => return E_INVALIDARG_HR,
        },
    };
    let units: Vec<u16> = owned.encode_utf16().chain(std::iter::once(0)).collect();
    let buf = hle_co_task_mem_alloc(units.len() * 2);
    if buf.is_null() {
        return E_FAIL;
    }
    ptr::copy_nonoverlapping(units.as_ptr(), buf.cast::<u16>(), units.len());
    ptr::write_unaligned(ppsz_out, buf.cast::<u16>());
    S_OK
});

b2_abi_fn!(pub hle_wnet_add_connection2_w(
    _lp_net_resource: *const c_void,
    _lp_password: *const u16,
    _lp_username: *const u16,
    _dw_flags: u32,
) -> u32 {
    // Sandboxed: never mount host network shares.
    ERROR_NOT_SUPPORTED
});

b2_abi_fn!(pub hle_wnet_cancel_connection2_w(
    _lp_name: *const u16,
    _dw_flags: u32,
    _f_force: i32,
) -> u32 {
    ERROR_NOT_SUPPORTED
});

b2_abi_fn!(pub hle_ole_get_clipboard(pp_data_obj: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_data_obj) {
        return E_POINTER;
    }
    ptr::write_unaligned(pp_data_obj, ptr::null_mut());
    E_NOTIMPL
});

b2_abi_fn!(pub hle_midi_out_message(_hmo: *mut c_void, _u_msg: u32, _dw1: usize, _dw2: usize) -> u32 {
    MMSYSERR_NODRIVER
});

// ---- Entry #314: WinMM MCI, Shlwapi IStream, Shell Icon, DPI/SPI, GDI RoundRect, OLE Ex, CRT ----

const MCIERR_UNSUPPORTED_FUNCTION: u32 = 274;
const REGDB_E_CLASSNOTREG_HR: i32 = 0x8004_0154u32 as i32;
const CLASS_E_NOAGGREGATION_HR: i32 = 0x8004_0110u32 as i32;

b2_abi_fn!(pub hle_mci_send_string_w(
    _lpsz_command: *const u16,
    lpsz_return_string: *mut u16,
    cch_return: u32,
    _hwnd_callback: *mut c_void,
) -> u32 {
    if is_valid_mut_ptr(lpsz_return_string) && cch_return > 0 {
        ptr::write_unaligned(lpsz_return_string, 0u16);
    }
    MCIERR_UNSUPPORTED_FUNCTION
});

#[cfg(target_arch = "x86_64")]
type IStreamReadFn = unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type IStreamReadFn = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut u32) -> i32;

#[cfg(target_arch = "x86_64")]
type IStreamSeekFn = unsafe extern "win64" fn(*mut c_void, i64, u32, *mut u64) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type IStreamSeekFn = unsafe extern "system" fn(*mut c_void, i64, u32, *mut u64) -> i32;

#[cfg(target_arch = "x86_64")]
type IStreamStatFn = unsafe extern "win64" fn(*mut c_void, *mut u8, u32) -> i32;
#[cfg(not(target_arch = "x86_64"))]
type IStreamStatFn = unsafe extern "system" fn(*mut c_void, *mut u8, u32) -> i32;

unsafe fn read_com_vtbl_slot(obj: *mut c_void, slot: usize) -> Option<usize> {
    if !is_valid_mut_ptr(obj) {
        return None;
    }
    let vtbl = ptr::read_unaligned(obj.cast::<*const usize>());
    if !is_valid_ptr(vtbl) {
        return None;
    }
    let entry = ptr::read_unaligned(vtbl.add(slot));
    if entry < MIN_VALID_GUEST_PTR {
        None
    } else {
        Some(entry)
    }
}

b2_abi_fn!(pub hle_istream_reset(pstm: *mut c_void) -> i32 {
    let Some(fn_addr) = read_com_vtbl_slot(pstm, 5) else {
        return E_INVALIDARG_HR;
    };
    let seek: IStreamSeekFn = std::mem::transmute(fn_addr);
    // STREAM_SEEK_SET = 0
    seek(pstm, 0, 0, ptr::null_mut())
});

b2_abi_fn!(pub hle_istream_read(pstm: *mut c_void, pv: *mut c_void, cb: u32) -> i32 {
    if cb == 0 {
        return S_OK;
    }
    if !is_valid_mut_ptr(pv) {
        return E_INVALIDARG_HR;
    }
    let Some(fn_addr) = read_com_vtbl_slot(pstm, 3) else {
        return E_INVALIDARG_HR;
    };
    let read_fn: IStreamReadFn = std::mem::transmute(fn_addr);
    let mut got: u32 = 0;
    let hr = read_fn(pstm, pv, cb, &mut got);
    if hr == S_OK && got != cb {
        E_FAIL
    } else {
        hr
    }
});

b2_abi_fn!(pub hle_istream_size(pstm: *mut c_void, pui: *mut u64) -> i32 {
    if !is_valid_mut_ptr(pui) {
        return E_INVALIDARG_HR;
    }
    ptr::write_unaligned(pui, 0);
    let Some(fn_addr) = read_com_vtbl_slot(pstm, 12) else {
        return E_INVALIDARG_HR;
    };
    let stat_fn: IStreamStatFn = std::mem::transmute(fn_addr);
    // STATSTG is 80 bytes on Win64; cbSize is at byte offset 16.
    let mut statstg = [0u8; 80];
    // STATFLAG_NONAME = 1
    let hr = stat_fn(pstm, statstg.as_mut_ptr(), 1);
    if hr >= 0 {
        let sz = ptr::read_unaligned(statstg.as_ptr().add(16).cast::<u64>());
        ptr::write_unaligned(pui, sz);
    }
    hr
});

b2_abi_fn!(pub hle_extract_icon_w(
    _h_inst: *mut c_void,
    _psz_exe_file_name: *const u16,
    _n_icon_index: u32,
) -> *mut c_void {
    // Sandboxed: never probe or extract icons from arbitrary host binaries.
    ptr::null_mut()
});

b2_abi_fn!(pub hle_get_window_dpi_awareness_context(_hwnd: *mut c_void) -> isize {
    default_os_ext().engine_ui.dpi_awareness_context()
});

b2_abi_fn!(pub hle_system_parameters_info_for_dpi(
    ui_action: u32,
    ui_param: u32,
    pv_param: *mut c_void,
    _f_win_ini: u32,
    _dpi: u32,
) -> i32 {
    if !is_valid_mut_ptr(pv_param) {
        return 0;
    }
    match ui_action {
        0x0001 => {
            // SPI_GETBEEP
            ptr::write_unaligned(pv_param.cast::<i32>(), 0);
            1
        }
        0x000A => {
            // SPI_GETKEYBOARDSPEED
            ptr::write_unaligned(pv_param.cast::<u32>(), 31);
            1
        }
        0x0016 => {
            // SPI_GETKEYBOARDDELAY
            ptr::write_unaligned(pv_param.cast::<i32>(), 1);
            1
        }
        0x001F => {
            // SPI_GETICONTITLELOGFONT (LOGFONTW is 92 bytes)
            let len = if ui_param == 0 {
                92
            } else {
                (ui_param as usize).min(92)
            };
            ptr::write_bytes(pv_param.cast::<u8>(), 0, len);
            1
        }
        0x0029 => {
            // SPI_GETNONCLIENTMETRICS (preserve cbSize header)
            let cb = ptr::read_unaligned(pv_param.cast::<u32>());
            if !(8..=2048).contains(&cb) {
                return 0;
            }
            ptr::write_bytes(pv_param.cast::<u8>(), 0, cb as usize);
            ptr::write_unaligned(pv_param.cast::<u32>(), cb);
            1
        }
        0x0030 => {
            // SPI_GETWORKAREA: RECT { 0, 0, 1920, 1080 }
            let rect = [0i32, 0i32, 1920i32, 1080i32];
            ptr::copy_nonoverlapping(rect.as_ptr().cast::<u8>(), pv_param.cast::<u8>(), 16);
            1
        }
        0x0042 => {
            // SPI_GETHIGHCONTRAST (preserve cbSize header)
            let cb = ptr::read_unaligned(pv_param.cast::<u32>());
            if !(8..=64).contains(&cb) {
                return 0;
            }
            ptr::write_bytes(pv_param.cast::<u8>(), 0, cb as usize);
            ptr::write_unaligned(pv_param.cast::<u32>(), cb);
            1
        }
        0x004A | 0x1042 => {
            // SPI_GETFONTSMOOTHING | SPI_GETCLIENTAREAANIMATION
            ptr::write_unaligned(pv_param.cast::<i32>(), 1);
            1
        }
        0x0066 => {
            // SPI_GETMOUSEHOVERTIME
            ptr::write_unaligned(pv_param.cast::<u32>(), 400);
            1
        }
        0x0068 | 0x006C => {
            // SPI_GETWHEELSCROLLLINES | SPI_GETWHEELSCROLLCHARS
            ptr::write_unaligned(pv_param.cast::<u32>(), 3);
            1
        }
        0x2006 => {
            // SPI_GETCARETWIDTH
            ptr::write_unaligned(pv_param.cast::<u32>(), 1);
            1
        }
        _ => 0,
    }
});

b2_abi_fn!(pub hle_round_rect(
    hdc: *mut c_void,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    width: i32,
    height: i32,
) -> i32 {
    if !is_valid_mut_ptr(hdc) {
        return 0;
    }
    let key = hdc as usize;
    let brush = super::godot_batch4::resolve_dc_brush(key);
    let pen = super::godot_batch4::resolve_dc_pen(key);
    let clip = super::godot_batch4::lookup_dc_clip_rect(key);
    super::gdi_raster::draw_round_rect(
        super::gdi_framebuffer::GdiFramebufferStore::global(),
        key,
        left,
        top,
        right,
        bottom,
        width,
        height,
        brush,
        pen,
        clip,
    );
    1
});

b2_abi_fn!(pub hle_co_create_instance_ex(
    rclsid: *const crate::d3d12_com::Guid,
    punk_outer: *mut c_void,
    _dw_cls_ctx: u32,
    _p_server_info: *const c_void,
    dw_count: u32,
    p_results: *mut c_void,
) -> i32 {
    if !is_valid_ptr(rclsid) || !is_valid_mut_ptr(p_results) || dw_count == 0 {
        return E_INVALIDARG_HR;
    }
    let hr = if !punk_outer.is_null() {
        CLASS_E_NOAGGREGATION_HR
    } else {
        REGDB_E_CLASSNOTREG_HR
    };
    // Win64 MULTI_QI layout: pIID (0), pItf (8), hr (16), pad (20) => 24 bytes.
    let base = p_results.cast::<u8>();
    for i in 0..(dw_count as usize) {
        let entry = base.add(i * 24);
        ptr::write_unaligned(entry.add(8).cast::<*mut c_void>(), ptr::null_mut());
        ptr::write_unaligned(entry.add(16).cast::<i32>(), hr);
    }
    hr
});

b2_abi_fn!(pub hle_crt_telli64(fd: i32) -> i64 {
    // Delegate to cli_batch8_ext::_lseek(fd, 0, SEEK_CUR).
    i64::from(super::cli_batch8_ext::hle_crt_lseek(fd, 0, 1))
});

// ---- Entry #315: Menu close & sandboxed power suspend refusal ----

b2_abi_fn!(pub hle_end_menu() -> i32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-endmenu
    1
});

b2_abi_fn!(pub hle_set_suspend_state(
    hibernate: u8,
    force: u8,
    wakeup_events_disabled: u8,
) -> u8 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/powrprof/nf-powrprof-setsuspendstate
    // Sandboxed: never suspend or hibernate the host machine.
    let _ = (hibernate, force, wakeup_events_disabled);
    0
});

b2_abi_fn!(pub hle_get_comm_timeouts(
    h_file: *mut c_void,
    lp_comm_timeouts: *mut [u32; 5],
) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getcommtimeouts
    if h_file.is_null() || !is_valid_mut_ptr(lp_comm_timeouts) {
        return 0;
    }
    ptr::write_unaligned(lp_comm_timeouts, [0u32; 5]);
    1
});

b2_abi_fn!(pub hle_reg_enum_value_a(
    hkey: *mut c_void,
    dw_index: u32,
    lp_value_name: *mut u8,
    lpcch_value_name: *mut u32,
    lp_reserved: *mut u32,
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
) -> u32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winreg/nf-winreg-regenumvaluea
    let _ = (dw_index, lp_reserved, lp_type, lp_data, lpcb_data);
    if hkey.is_null() || !is_valid_mut_ptr(lpcch_value_name) {
        return ERROR_INVALID_PARAMETER;
    }
    if is_valid_mut_ptr(lp_value_name) && ptr::read_unaligned(lpcch_value_name) > 0 {
        ptr::write_unaligned(lp_value_name, 0);
    }
    ptr::write_unaligned(lpcch_value_name, 0);
    259 // ERROR_NO_MORE_ITEMS
});

b2_abi_fn!(pub hle_reg_query_info_key_a(
    hkey: *mut c_void,
    lp_class: *mut u8,
    lpcch_class: *mut u32,
    lp_reserved: *mut u32,
    lpc_sub_keys: *mut u32,
    lpcb_max_sub_key_len: *mut u32,
    lpcb_max_class_len: *mut u32,
    lpc_values: *mut u32,
    lpcb_max_value_name_len: *mut u32,
    lpcb_max_value_len: *mut u32,
    lpcb_security_descriptor: *mut u32,
    lpft_last_write_time: *mut u64,
) -> u32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winreg/nf-winreg-regqueryinfokeya
    let _ = lp_reserved;
    if hkey.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    if is_valid_mut_ptr(lpcch_class) {
        if is_valid_mut_ptr(lp_class) && ptr::read_unaligned(lpcch_class) > 0 {
            ptr::write_unaligned(lp_class, 0);
        }
        ptr::write_unaligned(lpcch_class, 0);
    }
    for out in [
        lpc_sub_keys,
        lpcb_max_sub_key_len,
        lpcb_max_class_len,
        lpc_values,
        lpcb_max_value_name_len,
        lpcb_max_value_len,
        lpcb_security_descriptor,
    ] {
        if is_valid_mut_ptr(out) {
            ptr::write_unaligned(out, 0);
        }
    }
    if is_valid_mut_ptr(lpft_last_write_time) {
        ptr::write_unaligned(lpft_last_write_time, 0);
    }
    ERROR_SUCCESS
});

// ---- Entry #319: 3D/GPU/GUI unblocks (sandboxed, pure Rust std only) ----

static EMPTY_WIDE_CMDLINE: [u16; 1] = [0];
static NEXT_ENH_META_ID: AtomicUsize = AtomicUsize::new(0x454D_0001);
static THREAD_FP_ROUND: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static CO_SERVER_PROCESS_REFS: AtomicUsize = AtomicUsize::new(0);

b2_abi_fn!(pub hle_change_display_settings_a(
    lp_dev_mode: *const u8,
    dw_flags: u32,
) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-changedisplaysettingsa
    // Sandboxed: never alter the host monitor resolution or refresh rate.
    let _ = (lp_dev_mode, dw_flags);
    0 // DISP_CHANGE_SUCCESSFUL
});

b2_abi_fn!(pub hle_child_window_from_point_ex(
    hwnd_parent: *mut c_void,
    pt_x: i32,
    pt_y: i32,
    flags: u32,
) -> *mut c_void {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-childwindowfrompointex
    let _ = (pt_x, pt_y, flags);
    if hwnd_parent.is_null() {
        return ptr::null_mut();
    }
    hwnd_parent
});

b2_abi_fn!(pub hle_is_window_unicode(hwnd: *mut c_void) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-iswindowunicode
    i32::from(!hwnd.is_null())
});

b2_abi_fn!(pub hle_char_lower_buff_w(lpsz: *mut u16, cch_length: u32) -> u32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-charlowerbuffw
    if !is_valid_mut_ptr(lpsz) || cch_length == 0 {
        return 0;
    }
    let count = (cch_length as usize).min(1 << 20);
    for i in 0..count {
        let cu = ptr::read_unaligned(lpsz.add(i));
        if let Some(ch) = char::from_u32(u32::from(cu)) {
            let mut lower = ch.to_lowercase();
            if let Some(lc) = lower.next() {
                if lower.next().is_none() && (lc as u32) <= 0xFFFF {
                    ptr::write_unaligned(lpsz.add(i), lc as u16);
                }
            }
        }
    }
    count as u32
});

b2_abi_fn!(pub hle_copy_enh_meta_file_w(
    hemf_src: *mut c_void,
    lpsz_file: *const u16,
) -> *mut c_void {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-copyenhmetafilew
    let _ = lpsz_file;
    if hemf_src.is_null() {
        return ptr::null_mut();
    }
    // Sandboxed: no host file writes for enhanced metafiles.
    let _ = NEXT_ENH_META_ID.load(Ordering::Relaxed);
    ptr::null_mut()
});

b2_abi_fn!(pub hle_stretch_blt(
    hdc_dest: *mut c_void,
    x_dest: i32,
    y_dest: i32,
    w_dest: i32,
    h_dest: i32,
    hdc_src: *mut c_void,
    x_src: i32,
    y_src: i32,
    w_src: i32,
    h_src: i32,
    rop: u32,
) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-stretchblt
    const SRCCOPY: u32 = 0x00CC_0020;
    if hdc_dest.is_null() || hdc_src.is_null() {
        return 0;
    }
    if rop == SRCCOPY && w_dest != 0 && h_dest != 0 && w_src != 0 && h_src != 0 {
        let store = super::gdi_framebuffer::GdiFramebufferStore::global();
        if store.blit_hdc_to_hdc_scaled(
            hdc_dest as usize,
            x_dest,
            y_dest,
            w_dest,
            h_dest,
            hdc_src as usize,
            x_src,
            y_src,
            w_src,
            h_src,
        ) {
            super::gdi_framebuffer::present_and_capture_hdc(hdc_dest as usize);
        }
    }
    1
});

b2_abi_fn!(pub hle_copy_file_a(
    lp_existing_file_name: *const u8,
    lp_new_file_name: *const u8,
    b_fail_if_exists: i32,
) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-copyfilea
    if !is_valid_ptr(lp_existing_file_name) || !is_valid_ptr(lp_new_file_name) {
        return 0;
    }
    let Some(src_s) = super::read_cstr_bounded(lp_existing_file_name, 4096) else {
        return 0;
    };
    let Some(dst_s) = super::read_cstr_bounded(lp_new_file_name, 4096) else {
        return 0;
    };
    let mut src_w: Vec<u16> = src_s.encode_utf16().collect();
    src_w.push(0);
    let mut dst_w: Vec<u16> = dst_s.encode_utf16().collect();
    dst_w.push(0);
    let flags = if b_fail_if_exists != 0 { 0x0000_0001 } else { 0 };
    super::default_os_ext().godot_kernel32_final.copy_file_ex_w(
        src_w.as_ptr(),
        dst_w.as_ptr(),
        ptr::null(),
        ptr::null_mut(),
        ptr::null_mut(),
        flags,
    )
});

b2_abi_fn!(pub hle_sym_from_addr_w(
    h_process: *mut c_void,
    address: u64,
    displacement: *mut u64,
    symbol: *mut c_void,
) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/dbghelp/nf-dbghelp-symfromaddrw
    let _ = (h_process, address, symbol);
    if is_valid_mut_ptr(displacement) {
        ptr::write_unaligned(displacement, 0);
    }
    0
});

b2_abi_fn!(pub hle_dns_service_resolve(
    p_request: *const c_void,
    p_cancel: *mut c_void,
) -> u32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/windns/nf-windns-dnsserviceresolve
    let _ = (p_request, p_cancel);
    ERROR_NOT_SUPPORTED
});

b2_abi_fn!(pub hle_dns_service_browse(
    p_request: *const c_void,
    p_cancel: *mut c_void,
) -> u32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/windns/nf-windns-dnsservicebrowse
    let _ = (p_request, p_cancel);
    ERROR_NOT_SUPPORTED
});

b2_abi_fn!(pub hle_dns_service_free_instance(p_instance: *mut c_void) -> () {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/windns/nf-windns-dnsservicefreeinstance
    let _ = p_instance;
});

b2_abi_fn!(pub hle_dns_service_browse_cancel(p_cancel_handle: *mut c_void) -> u32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/windns/nf-windns-dnsservicebrowsecancel
    let _ = p_cancel_handle;
    ERROR_SUCCESS
});

b2_abi_fn!(pub hle_dns_service_resolve_cancel(p_cancel_handle: *mut c_void) -> u32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/windns/nf-windns-dnsserviceresolvecancel
    let _ = p_cancel_handle;
    ERROR_SUCCESS
});

b2_abi_fn!(pub hle_crt_resetstkoflw() -> i32 {
    // Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/resetstkoflw
    1
});

b2_abi_fn!(pub hle_crt_get_wide_winmain_command_line() -> *const u16 {
    // Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/get-narrow-winmain-command-line
    EMPTY_WIDE_CMDLINE.as_ptr()
});

b2_abi_fn!(pub hle_crt_stdio_common_vsnwprintf_s(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    max_count: usize,
    format: *const u16,
    locale: *mut c_void,
    arg_list: *mut c_void,
) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/vsnwprintf-s-vsnwprintf-s-l-vsnwprintf-s-vsnwprintf-s-l
    if !is_valid_mut_ptr(buffer) || buffer_count == 0 || !is_valid_ptr(format) {
        return -1;
    }
    let limit = if max_count == usize::MAX {
        buffer_count
    } else {
        max_count.saturating_add(1).min(buffer_count)
    };
    let n = super::cli_batch8_ext::hle_crt_stdio_common_vswprintf(
        options,
        buffer,
        limit,
        format,
        locale,
        arg_list.cast::<u64>(),
    );
    if n < 0 {
        ptr::write_unaligned(buffer, 0);
        return -1;
    }
    if (n as usize) >= buffer_count {
        ptr::write_unaligned(buffer.add(buffer_count - 1), 0);
        return -1;
    }
    n
});

b2_abi_fn!(pub hle_crt_wpopen(command: *const u16, mode: *const u16) -> *mut c_void {
    // Sandboxed: never spawn host shell commands from guest CRT `_wpopen`.
    let _ = (command, mode);
    ptr::null_mut()
});

b2_abi_fn!(pub hle_crt_llrintf(x: f32) -> i64 {
    x.round_ties_even() as i64
});

b2_abi_fn!(pub hle_crt_llrint(x: f64) -> i64 {
    x.round_ties_even() as i64
});

b2_abi_fn!(pub hle_crt_lroundf(x: f32) -> i32 {
    x.round() as i32
});

b2_abi_fn!(pub hle_crt_llroundf(x: f32) -> i64 {
    x.round() as i64
});

b2_abi_fn!(pub hle_crt_llround(x: f64) -> i64 {
    x.round() as i64
});

b2_abi_fn!(pub hle_crt_logbf(x: f32) -> f32 {
    if x == 0.0 {
        f32::NEG_INFINITY
    } else if x.is_infinite() {
        f32::INFINITY
    } else if x.is_nan() {
        x
    } else {
        let bits = x.to_bits() & 0x7FFF_FFFF;
        let exp = (bits >> 23) as i32;
        if exp == 0 {
            let lead = (bits & 0x007F_FFFF).leading_zeros() as i32;
            (-126 - (lead - 8)) as f32
        } else {
            (exp - 127) as f32
        }
    }
});

b2_abi_fn!(pub hle_crt_fpclass(x: f64) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/fpclass-fpclassf
    use std::num::FpCategory;
    let neg = x.is_sign_negative();
    match x.classify() {
        FpCategory::Nan => 0x0002, // _FPCLASS_QNAN
        FpCategory::Infinite => {
            if neg {
                0x0004 // _FPCLASS_NINF
            } else {
                0x0200 // _FPCLASS_PINF
            }
        }
        FpCategory::Zero => {
            if neg {
                0x0020 // _FPCLASS_NZ
            } else {
                0x0040 // _FPCLASS_PZ
            }
        }
        FpCategory::Subnormal => {
            if neg {
                0x0010 // _FPCLASS_ND
            } else {
                0x0080 // _FPCLASS_PD
            }
        }
        FpCategory::Normal => {
            if neg {
                0x0008 // _FPCLASS_NN
            } else {
                0x0100 // _FPCLASS_PN
            }
        }
    }
});

b2_abi_fn!(pub hle_crt_fegetround() -> i32 {
    THREAD_FP_ROUND.load(Ordering::Relaxed)
});

b2_abi_fn!(pub hle_crt_fesetround(round: i32) -> i32 {
    // Spec: FE_TONEAREST=0x0000, FE_DOWNWARD=0x0100, FE_UPWARD=0x0200, FE_TOWARDZERO=0x0300
    if matches!(round, 0x0000 | 0x0100 | 0x0200 | 0x0300) {
        THREAD_FP_ROUND.store(round, Ordering::Relaxed);
        0
    } else {
        -1
    }
});

b2_abi_fn!(pub hle_crt_clearfp() -> u32 {
    0
});

b2_abi_fn!(pub hle_crt_atoi64(s: *const u8) -> i64 {
    if !is_valid_ptr(s) {
        return 0;
    }
    let Some(text) = super::read_cstr_bounded(s, 128) else {
        return 0;
    };
    let t = text.trim_start();
    let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = t.strip_prefix('+') {
        (false, r)
    } else {
        (false, t)
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return 0;
    }
    let val = digits.parse::<i128>().unwrap_or(i64::MAX as i128);
    if neg {
        (-val).clamp(i64::MIN as i128, i64::MAX as i128) as i64
    } else {
        val.clamp(i64::MIN as i128, i64::MAX as i128) as i64
    }
});

const IID_IUNKNOWN_BYTES: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
const IID_IMALLOC_BYTES: [u8; 16] = [
    0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const MEMCTX_TASK: u32 = 1;

#[repr(C)]
struct IMallocVtbl {
    query_interface: *const (),
    add_ref: *const (),
    release: *const (),
    alloc: *const (),
    realloc: *const (),
    free: *const (),
    get_size: *const (),
    did_alloc: *const (),
    heap_minimize: *const (),
}

// SAFETY: `IMallocVtbl` contains only immutable `'static` function pointers.
unsafe impl Sync for IMallocVtbl {}

#[repr(C)]
struct IMallocObject {
    vtbl: *const IMallocVtbl,
}

// SAFETY: `IMallocObject` holds an immutable pointer to a `'static` vtable with no interior mutability.
unsafe impl Sync for IMallocObject {}

b2_abi_fn!(pub imalloc_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    if !is_valid_ptr(riid) {
        return E_NOINTERFACE;
    }
    let mut iid = [0u8; 16];
    ptr::copy_nonoverlapping(riid, iid.as_mut_ptr(), 16);
    if iid == IID_IUNKNOWN_BYTES || iid == IID_IMALLOC_BYTES {
        ptr::write_unaligned(ppv, this);
        S_OK
    } else {
        E_NOINTERFACE
    }
});

b2_abi_fn!(pub imalloc_add_ref(_this: *mut c_void) -> u32 {
    1
});

b2_abi_fn!(pub imalloc_release(_this: *mut c_void) -> u32 {
    1
});

b2_abi_fn!(pub imalloc_alloc(_this: *mut c_void, cb: usize) -> *mut c_void {
    super::default_os_ext().com.task_mem_alloc(cb, None)
});

b2_abi_fn!(pub imalloc_realloc(_this: *mut c_void, pv: *mut c_void, cb: usize) -> *mut c_void {
    super::default_os_ext().com.task_mem_realloc(pv, cb, None)
});

b2_abi_fn!(pub imalloc_free(_this: *mut c_void, pv: *mut c_void) -> () {
    super::default_os_ext().com.task_mem_free(pv, None);
});

b2_abi_fn!(pub imalloc_get_size(_this: *mut c_void, pv: *mut c_void) -> usize {
    if pv.is_null() {
        return usize::MAX;
    }
    super::default_os_ext()
        .com
        .task_mem_size(pv)
        .unwrap_or(usize::MAX)
});

b2_abi_fn!(pub imalloc_did_alloc(_this: *mut c_void, pv: *mut c_void) -> i32 {
    if pv.is_null() {
        return -1;
    }
    i32::from(super::default_os_ext().com.is_tracked_ptr(pv))
});

b2_abi_fn!(pub imalloc_heap_minimize(_this: *mut c_void) -> () {});

static TASK_MALLOC_VTBL: IMallocVtbl = IMallocVtbl {
    query_interface: imalloc_query_interface as *const (),
    add_ref: imalloc_add_ref as *const (),
    release: imalloc_release as *const (),
    alloc: imalloc_alloc as *const (),
    realloc: imalloc_realloc as *const (),
    free: imalloc_free as *const (),
    get_size: imalloc_get_size as *const (),
    did_alloc: imalloc_did_alloc as *const (),
    heap_minimize: imalloc_heap_minimize as *const (),
};

static TASK_MALLOC_OBJ: IMallocObject = IMallocObject {
    vtbl: &TASK_MALLOC_VTBL,
};

b2_abi_fn!(pub hle_co_get_malloc(dw_mem_context: u32, pp_malloc: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_malloc) {
        return E_POINTER;
    }
    ptr::write_unaligned(pp_malloc, ptr::null_mut());
    if dw_mem_context != MEMCTX_TASK {
        return E_INVALIDARG_HR;
    }
    ptr::write_unaligned(pp_malloc, ptr::addr_of!(TASK_MALLOC_OBJ).cast_mut().cast());
    S_OK
});

b2_abi_fn!(pub hle_co_revoke_class_object(dw_register: u32) -> i32 {
    let _ = dw_register;
    S_OK
});

b2_abi_fn!(pub hle_co_add_ref_server_process() -> u32 {
    (CO_SERVER_PROCESS_REFS.fetch_add(1, Ordering::Relaxed) + 1) as u32
});

b2_abi_fn!(pub hle_co_release_server_process() -> u32 {
    let mut cur = CO_SERVER_PROCESS_REFS.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(1);
        match CO_SERVER_PROCESS_REFS.compare_exchange_weak(
            cur,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return next as u32,
            Err(actual) => cur = actual,
        }
    }
});

b2_abi_fn!(pub hle_co_resume_class_objects() -> i32 {
    S_OK
});

b2_abi_fn!(pub hle_il_create_from_path_w(psz_path: *const u16) -> *mut c_void {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/shlobj_core/nf-shlobj_core-ilcreatefrompathw
    if !is_valid_ptr(psz_path) {
        return ptr::null_mut();
    }
    let mut len = 0usize;
    while len < 4096 {
        if ptr::read_unaligned(psz_path.add(len)) == 0 {
            break;
        }
        len += 1;
    }
    let byte_len = 2 + (len + 1) * 2 + 2;
    let buf = hle_co_task_mem_alloc(byte_len).cast::<u8>();
    if buf.is_null() {
        return ptr::null_mut();
    }
    ptr::write_bytes(buf, 0, byte_len);
    let cb = (2 + (len + 1) * 2) as u16;
    ptr::write_unaligned(buf.cast::<u16>(), cb);
    for i in 0..len {
        let cu = ptr::read_unaligned(psz_path.add(i));
        ptr::write_unaligned(buf.add(2 + i * 2).cast::<u16>(), cu);
    }
    buf.cast::<c_void>()
});

b2_abi_fn!(pub hle_sh_create_item_from_id_list(
    pidl: *const c_void,
    riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    let _ = (pidl, riid);
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    E_NOTIMPL
});

b2_abi_fn!(pub hle_sh_get_path_from_id_list_ex(
    pidl: *const c_void,
    psz_path: *mut u16,
    cch_path: u32,
    u_opts: u32,
) -> i32 {
    let _ = u_opts;
    if !is_valid_ptr(pidl) || !is_valid_mut_ptr(psz_path) || cch_path == 0 {
        return 0;
    }
    let cb = ptr::read_unaligned(pidl.cast::<u16>()) as usize;
    if !(4..=8196).contains(&cb) || cb % 2 != 0 {
        ptr::write_unaligned(psz_path, 0);
        return 0;
    }
    let wlen = (cb - 2) / 2;
    let max_copy = wlen.min(cch_path as usize);
    let src = pidl.cast::<u8>().add(2).cast::<u16>();
    for i in 0..max_copy {
        ptr::write_unaligned(psz_path.add(i), ptr::read_unaligned(src.add(i)));
    }
    ptr::write_unaligned(psz_path.add((cch_path - 1) as usize), 0);
    1
});

b2_abi_fn!(pub hle_sh_open_with_dialog(hwnd_parent: *mut c_void, poainfo: *const c_void) -> i32 {
    let _ = (hwnd_parent, poainfo);
    E_NOTIMPL
});

b2_abi_fn!(pub hle_sh_create_stream_on_file_ex(
    psz_file: *const u16,
    grf_mode: u32,
    _dw_attributes: u32,
    f_create: i32,
    _pstm_template: *mut c_void,
    ppstm: *mut *mut c_void,
) -> i32 {
    super::human_cpp_batch7::create_file_stream_on_path_w(psz_file, grf_mode, f_create != 0, ppstm)
});

b2_abi_fn!(pub hle_ps_get_property_key_from_name(
    psz_name: *const u16,
    ppropkey: *mut u8,
) -> i32 {
    let _ = psz_name;
    if !is_valid_mut_ptr(ppropkey) {
        return E_POINTER;
    }
    ptr::write_bytes(ppropkey, 0, 20);
    E_FAIL
});

b2_abi_fn!(pub hle_rtl_dll_shutdown_in_progress() -> u8 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/devnotes/rtldllshutdowninprogress
    0
});

b2_abi_fn!(pub hle_load_string_w(
    h_instance: *mut c_void,
    u_id: u32,
    lp_buffer: *mut u16,
    cch_buffer_max: i32,
) -> i32 {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-loadstringw
    if cch_buffer_max < 0 {
        return 0;
    }
    let Some(text) = super::default_os_ext()
        .kernel32_rsrc
        .load_string_resource(h_instance as usize, u_id)
    else {
        if is_valid_mut_ptr(lp_buffer) && cch_buffer_max > 0 {
            ptr::write_unaligned(lp_buffer, 0);
        }
        return 0;
    };
    let units: Vec<u16> = text.encode_utf16().collect();
    if cch_buffer_max == 0 {
        if !is_valid_mut_ptr(lp_buffer) {
            return 0;
        }
        // Win32 contract: when `cchBufferMax == 0`, store a read-only pointer into `lpBuffer`.
        let mut pinned = units.clone();
        pinned.push(0);
        let leaked = Box::leak(pinned.into_boxed_slice());
        ptr::write_unaligned(lp_buffer.cast::<*const u16>(), leaked.as_ptr());
        return units.len() as i32;
    }
    if !is_valid_mut_ptr(lp_buffer) {
        return 0;
    }
    let copy_len = units.len().min((cch_buffer_max as usize).saturating_sub(1));
    ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, copy_len);
    ptr::write_unaligned(lp_buffer.add(copy_len), 0);
    copy_len as i32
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
        ("user32.dll", "TranslateAcceleratorA") => {
            hle_translate_accelerator_a as *const () as usize
        }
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
        ("user32.dll", "IsValidDpiAwarenessContext") => {
            hle_is_valid_dpi_awareness_context as *const () as usize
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
        // Entry #308: PROPVARIANT/VARIANT conversions (iced-cube), Win32/OLE/WTS/SCM (NyaTerm),
        // and MIDI/display/APC helpers.
        ("ole32.dll" | "combase.dll", "PropVariantCopy") => {
            hle_prop_variant_copy as *const () as usize
        }
        ("propsys.dll", "PropVariantCompareEx") => {
            hle_prop_variant_compare_ex as *const () as usize
        }
        ("propsys.dll", "PropVariantToBoolean") | ("propsys.dll", "VariantToBoolean") => {
            hle_prop_variant_to_boolean as *const () as usize
        }
        ("propsys.dll", "PropVariantToDouble") | ("propsys.dll", "VariantToDouble") => {
            hle_prop_variant_to_double as *const () as usize
        }
        ("propsys.dll", "PropVariantToInt16") | ("propsys.dll", "VariantToInt16") => {
            hle_prop_variant_to_int16 as *const () as usize
        }
        ("propsys.dll", "PropVariantToInt32") | ("propsys.dll", "VariantToInt32") => {
            hle_prop_variant_to_int32 as *const () as usize
        }
        ("propsys.dll", "PropVariantToInt64") | ("propsys.dll", "VariantToInt64") => {
            hle_prop_variant_to_int64 as *const () as usize
        }
        ("propsys.dll", "PropVariantToUInt16") | ("propsys.dll", "VariantToUInt16") => {
            hle_prop_variant_to_uint16 as *const () as usize
        }
        ("propsys.dll", "PropVariantToUInt32") | ("propsys.dll", "VariantToUInt32") => {
            hle_prop_variant_to_uint32 as *const () as usize
        }
        ("propsys.dll", "PropVariantToUInt64") | ("propsys.dll", "VariantToUInt64") => {
            hle_prop_variant_to_uint64 as *const () as usize
        }
        ("propsys.dll", "PropVariantToVariant") => {
            hle_prop_variant_to_variant as *const () as usize
        }
        ("propsys.dll", "VariantToPropVariant") => {
            hle_variant_to_prop_variant as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "lstrcmpW") => hle_lstrcmp_w as *const () as usize,
        ("user32.dll", "CharNextW") => hle_char_next_w as *const () as usize,
        ("oleaut32.dll", "LoadTypeLib") => hle_load_type_lib as *const () as usize,
        ("oleaut32.dll", "LoadRegTypeLib") => hle_load_reg_type_lib as *const () as usize,
        ("oleaut32.dll", "OleCreateFontIndirect") => {
            hle_ole_create_font_indirect as *const () as usize
        }
        ("advapi32.dll", "QueryServiceConfigW") => hle_query_service_config_w as *const () as usize,
        ("advapi32.dll", "QueryServiceConfig2W") => {
            hle_query_service_config2_w as *const () as usize
        }
        ("advapi32.dll", "StartServiceW") => hle_start_service_w as *const () as usize,
        ("advapi32.dll", "ChangeServiceConfigW") => {
            hle_change_service_config_w as *const () as usize
        }
        ("shell32.dll", "SHCreateStdEnumFmtEtc") => {
            hle_sh_create_std_enum_fmt_etc as *const () as usize
        }
        ("user32.dll", "GetRegisteredRawInputDevices") => {
            hle_get_registered_raw_input_devices as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CLSIDFromProgID") => {
            hle_clsid_from_prog_id as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoGetClassObject") => {
            hle_co_get_class_object as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "OleSetClipboard") => {
            hle_ole_set_clipboard as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "OleIsCurrentClipboard") => {
            hle_ole_is_current_clipboard as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "OleLockRunning") => {
            hle_ole_lock_running as *const () as usize
        }
        ("wtsapi32.dll", "WTSQuerySessionInformationW") => {
            hle_wts_query_session_information_w as *const () as usize
        }
        ("wtsapi32.dll", "WTSEnumerateSessionsW") => {
            hle_wts_enumerate_sessions_w as *const () as usize
        }
        ("wtsapi32.dll", "WTSFreeMemory") => hle_wts_free_memory as *const () as usize,
        ("iphlpapi.dll", "GetIpNetTable") => hle_get_ip_net_table as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "QueueUserAPC") => {
            hle_queue_user_apc as *const () as usize
        }
        ("user32.dll", "EnumDisplaySettingsA") => hle_enum_display_settings_a as *const () as usize,
        ("winmm.dll", "midiOutGetNumDevs") => hle_midi_out_get_num_devs as *const () as usize,
        ("winmm.dll", "midiOutGetDevCapsW") => hle_midi_out_get_dev_caps_w as *const () as usize,
        ("winmm.dll", "midiOutOpen") => hle_midi_out_open as *const () as usize,
        ("winmm.dll", "midiOutPrepareHeader") => hle_midi_out_prepare_header as *const () as usize,
        ("winmm.dll", "midiOutUnprepareHeader") => {
            hle_midi_out_unprepare_header as *const () as usize
        }
        ("winmm.dll", "midiOutShortMsg") => hle_midi_out_short_msg as *const () as usize,
        ("winmm.dll", "midiOutLongMsg") => hle_midi_out_long_msg as *const () as usize,
        ("winmm.dll", "midiOutReset") => hle_midi_out_reset as *const () as usize,
        ("winmm.dll", "midiOutClose") => hle_midi_out_close as *const () as usize,
        ("winmm.dll", "midiOutMessage") => hle_midi_out_message as *const () as usize,
        ("propsys.dll", "PropVariantToStringAlloc") => {
            hle_prop_variant_to_string_alloc as *const () as usize
        }
        ("mpr.dll", "WNetAddConnection2W") => hle_wnet_add_connection2_w as *const () as usize,
        ("mpr.dll", "WNetCancelConnection2W") => {
            hle_wnet_cancel_connection2_w as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "OleGetClipboard") => {
            hle_ole_get_clipboard as *const () as usize
        }
        ("winmm.dll", "mciSendStringW") => hle_mci_send_string_w as *const () as usize,
        ("shlwapi.dll", "IStream_Reset") => hle_istream_reset as *const () as usize,
        ("shlwapi.dll", "IStream_Read") => hle_istream_read as *const () as usize,
        ("shlwapi.dll", "IStream_Size") => hle_istream_size as *const () as usize,
        ("shell32.dll", "ExtractIconW") => hle_extract_icon_w as *const () as usize,
        ("user32.dll", "GetWindowDpiAwarenessContext") => {
            hle_get_window_dpi_awareness_context as *const () as usize
        }
        ("user32.dll", "SystemParametersInfoForDpi") => {
            hle_system_parameters_info_for_dpi as *const () as usize
        }
        ("gdi32.dll", "RoundRect") => hle_round_rect as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoCreateInstanceEx") => {
            hle_co_create_instance_ex as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_telli64") => hle_crt_telli64 as *const () as usize,
        ("user32.dll", "EndMenu") => hle_end_menu as *const () as usize,
        ("powrprof.dll", "SetSuspendState") => hle_set_suspend_state as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetCommTimeouts") => {
            hle_get_comm_timeouts as *const () as usize
        }
        ("advapi32.dll", "RegEnumValueA") => hle_reg_enum_value_a as *const () as usize,
        ("advapi32.dll", "RegQueryInfoKeyA") => hle_reg_query_info_key_a as *const () as usize,
        ("user32.dll", "ChangeDisplaySettingsA") => {
            hle_change_display_settings_a as *const () as usize
        }
        ("user32.dll", "ChildWindowFromPointEx") => {
            hle_child_window_from_point_ex as *const () as usize
        }
        ("user32.dll", "IsWindowUnicode") => hle_is_window_unicode as *const () as usize,
        ("user32.dll", "CharLowerBuffW") => hle_char_lower_buff_w as *const () as usize,
        ("gdi32.dll", "CopyEnhMetaFileW") => hle_copy_enh_meta_file_w as *const () as usize,
        ("gdi32.dll", "StretchBlt") => hle_stretch_blt as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "CopyFileA") => hle_copy_file_a as *const () as usize,
        ("dbghelp.dll", "SymFromAddrW") => hle_sym_from_addr_w as *const () as usize,
        ("dnsapi.dll", "DnsServiceResolve") => hle_dns_service_resolve as *const () as usize,
        ("dnsapi.dll", "DnsServiceBrowse") => hle_dns_service_browse as *const () as usize,
        ("dnsapi.dll", "DnsServiceFreeInstance") => {
            hle_dns_service_free_instance as *const () as usize
        }
        ("dnsapi.dll", "DnsServiceBrowseCancel") => {
            hle_dns_service_browse_cancel as *const () as usize
        }
        ("dnsapi.dll", "DnsServiceResolveCancel") => {
            hle_dns_service_resolve_cancel as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_resetstkoflw") => {
            hle_crt_resetstkoflw as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_get_wide_winmain_command_line") => {
            hle_crt_get_wide_winmain_command_line as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__stdio_common_vsnwprintf_s") => {
            hle_crt_stdio_common_vsnwprintf_s as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_wpopen") => hle_crt_wpopen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "llrintf") => hle_crt_llrintf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "llrint") => hle_crt_llrint as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "lroundf") => hle_crt_lroundf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "llroundf") => hle_crt_llroundf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "llround") => hle_crt_llround as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "logbf") => hle_crt_logbf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_fpclass") => hle_crt_fpclass as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fegetround") => hle_crt_fegetround as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fesetround") => hle_crt_fesetround as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_clearfp") => hle_crt_clearfp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_atoi64") => hle_crt_atoi64 as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoGetMalloc") => hle_co_get_malloc as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoRevokeClassObject") => {
            hle_co_revoke_class_object as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoAddRefServerProcess") => {
            hle_co_add_ref_server_process as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoReleaseServerProcess") => {
            hle_co_release_server_process as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoResumeClassObjects") => {
            hle_co_resume_class_objects as *const () as usize
        }
        ("shell32.dll", "ILCreateFromPathW") => hle_il_create_from_path_w as *const () as usize,
        ("shell32.dll", "SHCreateItemFromIDList") => {
            hle_sh_create_item_from_id_list as *const () as usize
        }
        ("shell32.dll", "SHGetPathFromIDListEx") => {
            hle_sh_get_path_from_id_list_ex as *const () as usize
        }
        ("shell32.dll", "SHOpenWithDialog") => hle_sh_open_with_dialog as *const () as usize,
        ("shlwapi.dll", "SHCreateStreamOnFileEx") => {
            hle_sh_create_stream_on_file_ex as *const () as usize
        }
        ("propsys.dll", "PSGetPropertyKeyFromName") => {
            hle_ps_get_property_key_from_name as *const () as usize
        }
        ("ntdll.dll", "RtlDllShutdownInProgress") => {
            hle_rtl_dll_shutdown_in_progress as *const () as usize
        }
        ("user32.dll", "LoadStringW") => hle_load_string_w as *const () as usize,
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
            ("user32.dll", "TranslateAcceleratorA"),
            ("user32.dll", "TranslateAcceleratorW"),
            ("user32.dll", "GetAwarenessFromDpiAwarenessContext"),
            ("user32.dll", "GetThreadDpiAwarenessContext"),
            ("user32.dll", "SetThreadDpiAwarenessContext"),
            ("user32.dll", "IsValidDpiAwarenessContext"),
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

    #[test]
    fn entry308_propvariant_win32_ole_wts_and_midi_exports() {
        let pairs = [
            ("ole32.dll", "PropVariantCopy"),
            ("propsys.dll", "PropVariantCompareEx"),
            ("propsys.dll", "PropVariantToBoolean"),
            ("propsys.dll", "PropVariantToDouble"),
            ("propsys.dll", "PropVariantToInt16"),
            ("propsys.dll", "PropVariantToInt32"),
            ("propsys.dll", "PropVariantToInt64"),
            ("propsys.dll", "PropVariantToUInt16"),
            ("propsys.dll", "PropVariantToUInt32"),
            ("propsys.dll", "PropVariantToUInt64"),
            ("propsys.dll", "PropVariantToVariant"),
            ("propsys.dll", "VariantToBoolean"),
            ("propsys.dll", "VariantToDouble"),
            ("propsys.dll", "VariantToInt16"),
            ("propsys.dll", "VariantToInt32"),
            ("propsys.dll", "VariantToInt64"),
            ("propsys.dll", "VariantToPropVariant"),
            ("propsys.dll", "VariantToUInt16"),
            ("propsys.dll", "VariantToUInt32"),
            ("propsys.dll", "VariantToUInt64"),
            ("kernel32.dll", "lstrcmpW"),
            ("user32.dll", "CharNextW"),
            ("oleaut32.dll", "LoadTypeLib"),
            ("oleaut32.dll", "LoadRegTypeLib"),
            ("oleaut32.dll", "OleCreateFontIndirect"),
            ("advapi32.dll", "QueryServiceConfigW"),
            ("advapi32.dll", "QueryServiceConfig2W"),
            ("advapi32.dll", "StartServiceW"),
            ("advapi32.dll", "ChangeServiceConfigW"),
            ("shell32.dll", "SHCreateStdEnumFmtEtc"),
            ("user32.dll", "GetRegisteredRawInputDevices"),
            ("ole32.dll", "CLSIDFromProgID"),
            ("ole32.dll", "CoGetClassObject"),
            ("ole32.dll", "OleSetClipboard"),
            ("ole32.dll", "OleIsCurrentClipboard"),
            ("ole32.dll", "OleLockRunning"),
            ("wtsapi32.dll", "WTSQuerySessionInformationW"),
            ("wtsapi32.dll", "WTSEnumerateSessionsW"),
            ("wtsapi32.dll", "WTSFreeMemory"),
            ("iphlpapi.dll", "GetIpNetTable"),
            ("kernel32.dll", "QueueUserAPC"),
            ("user32.dll", "EnumDisplaySettingsA"),
            ("winmm.dll", "midiOutGetNumDevs"),
            ("winmm.dll", "midiOutGetDevCapsW"),
            ("winmm.dll", "midiOutOpen"),
            ("winmm.dll", "midiOutPrepareHeader"),
            ("winmm.dll", "midiOutUnprepareHeader"),
            ("winmm.dll", "midiOutShortMsg"),
            ("winmm.dll", "midiOutLongMsg"),
            ("winmm.dll", "midiOutReset"),
            ("winmm.dll", "midiOutClose"),
            ("winmm.dll", "midiOutMessage"),
            ("propsys.dll", "PropVariantToStringAlloc"),
            ("mpr.dll", "WNetAddConnection2W"),
            ("mpr.dll", "WNetCancelConnection2W"),
            ("ole32.dll", "OleGetClipboard"),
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
            let mut src = [0u8; PROPVARIANT_SIZE];
            let mut dst = [0u8; PROPVARIANT_SIZE];
            ptr::write_unaligned(src.as_mut_ptr().cast::<u16>(), VT_I4);
            ptr::write_unaligned(src.as_mut_ptr().add(8).cast::<i32>(), -42);
            assert_eq!(
                hle_prop_variant_copy(dst.as_mut_ptr().cast(), src.as_ptr().cast()),
                S_OK
            );
            let mut i32_out: i32 = 0;
            assert_eq!(
                hle_prop_variant_to_int32(dst.as_ptr().cast(), &mut i32_out),
                S_OK
            );
            assert_eq!(i32_out, -42);
            let mut f64_out: f64 = 0.0;
            assert_eq!(
                hle_prop_variant_to_double(dst.as_ptr().cast(), &mut f64_out),
                S_OK
            );
            assert_eq!(f64_out, -42.0);
            let mut b_out: i32 = 0;
            assert_eq!(
                hle_prop_variant_to_boolean(dst.as_ptr().cast(), &mut b_out),
                S_OK
            );
            assert_eq!(b_out, 1);
            let mut u32_out: u32 = 99;
            assert_eq!(
                hle_prop_variant_to_uint32(dst.as_ptr().cast(), &mut u32_out),
                E_INVALIDARG_HR
            );

            let mut pv2 = [0u8; PROPVARIANT_SIZE];
            ptr::write_unaligned(pv2.as_mut_ptr().cast::<u16>(), VT_I4);
            ptr::write_unaligned(pv2.as_mut_ptr().add(8).cast::<i32>(), 10);
            assert_eq!(
                hle_prop_variant_compare_ex(dst.as_ptr().cast(), pv2.as_ptr().cast(), 0, 0),
                -1
            );
            assert_eq!(
                hle_prop_variant_compare_ex(pv2.as_ptr().cast(), dst.as_ptr().cast(), 0, 0),
                1
            );
            assert_eq!(
                hle_prop_variant_compare_ex(pv2.as_ptr().cast(), pv2.as_ptr().cast(), 0, 0),
                0
            );

            let mut bool_pv = [0u8; PROPVARIANT_SIZE];
            ptr::write_unaligned(bool_pv.as_mut_ptr().cast::<u16>(), VT_BOOL);
            ptr::write_unaligned(bool_pv.as_mut_ptr().add(8).cast::<i16>(), VARIANT_BOOL_TRUE);
            assert_eq!(
                hle_prop_variant_to_boolean(bool_pv.as_ptr().cast(), &mut b_out),
                S_OK
            );
            assert_eq!(b_out, 1);
            ptr::write_unaligned(
                bool_pv.as_mut_ptr().add(8).cast::<i16>(),
                VARIANT_BOOL_FALSE,
            );
            assert_eq!(
                hle_prop_variant_to_boolean(bool_pv.as_ptr().cast(), &mut b_out),
                S_OK
            );
            assert_eq!(b_out, 0);

            let a: [u16; 3] = [b'a' as u16, b'b' as u16, 0];
            let b: [u16; 3] = [b'a' as u16, b'c' as u16, 0];
            assert_eq!(hle_lstrcmp_w(a.as_ptr(), a.as_ptr()), 0);
            assert_eq!(hle_lstrcmp_w(a.as_ptr(), b.as_ptr()), -1);
            assert_eq!(hle_lstrcmp_w(b.as_ptr(), a.as_ptr()), 1);
            assert_eq!(hle_char_next_w(a.as_ptr()), a.as_ptr().add(1));
            assert_eq!(hle_char_next_w(a.as_ptr().add(2)), a.as_ptr().add(2));

            let mut sz: u32 = 99;
            assert_eq!(
                hle_get_ip_net_table(ptr::null_mut(), &mut sz, 0),
                ERROR_NO_DATA_CODE
            );
            assert_eq!(sz, 0);

            assert_eq!(hle_midi_out_get_num_devs(), 0);
            let mut hmo: *mut c_void = 0x10000 as *mut c_void;
            assert_eq!(hle_midi_out_open(&mut hmo, 0, 0, 0, 0), MMSYSERR_NODRIVER);
            assert!(hmo.is_null());

            let mut dm = [0u8; 160];
            ptr::write_unaligned(dm.as_mut_ptr().add(36).cast::<u16>(), 160);
            assert_eq!(
                hle_enum_display_settings_a(ptr::null(), ENUM_CURRENT_SETTINGS, dm.as_mut_ptr()),
                1
            );
            assert_eq!(
                ptr::read_unaligned(dm.as_ptr().add(108).cast::<u32>()),
                1920
            );
            assert_eq!(
                ptr::read_unaligned(dm.as_ptr().add(112).cast::<u32>()),
                1080
            );

            let mut wstr: *mut u16 = ptr::null_mut();
            assert_eq!(
                hle_prop_variant_to_string_alloc(dst.as_ptr().cast(), &mut wstr),
                S_OK
            );
            assert!(!wstr.is_null());
            let slen = read_utf16_slice_len(wstr, 32);
            let s = String::from_utf16_lossy(std::slice::from_raw_parts(wstr, slen));
            assert_eq!(s, "-42");
            hle_co_task_mem_free(wstr.cast());
            assert_eq!(
                hle_wnet_add_connection2_w(ptr::null(), ptr::null(), ptr::null(), 0),
                ERROR_NOT_SUPPORTED
            );
            assert_eq!(
                hle_wnet_cancel_connection2_w(ptr::null(), 0, 0),
                ERROR_NOT_SUPPORTED
            );
            let mut dobj: *mut c_void = 0x10000 as *mut c_void;
            assert_eq!(hle_ole_get_clipboard(&mut dobj), E_NOTIMPL);
            assert!(dobj.is_null());
        }
    }

    #[test]
    fn entry314_gui_apps_exports() {
        let pairs = [
            ("winmm.dll", "mciSendStringW"),
            ("shlwapi.dll", "IStream_Reset"),
            ("shlwapi.dll", "IStream_Read"),
            ("shlwapi.dll", "IStream_Size"),
            ("shell32.dll", "ExtractIconW"),
            ("user32.dll", "GetWindowDpiAwarenessContext"),
            ("user32.dll", "SystemParametersInfoForDpi"),
            ("gdi32.dll", "RoundRect"),
            ("ole32.dll", "CoCreateInstanceEx"),
            ("msvcrt.dll", "_telli64"),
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
            let mut ret_buf = [0x41u16; 8];
            assert_eq!(
                hle_mci_send_string_w(ptr::null(), ret_buf.as_mut_ptr(), 8, ptr::null_mut()),
                MCIERR_UNSUPPORTED_FUNCTION
            );
            assert_eq!(ret_buf[0], 0);
            assert!(hle_extract_icon_w(ptr::null_mut(), ptr::null(), 0).is_null());
            assert!(matches!(
                hle_get_window_dpi_awareness_context(ptr::null_mut()),
                -5..=-1
            ));

            let mut rect = [0i32; 4];
            assert_eq!(
                hle_system_parameters_info_for_dpi(0x0030, 0, rect.as_mut_ptr().cast(), 0, 96),
                1
            );
            assert_eq!(rect, [0, 0, 1920, 1080]);
            let mut lines = 0u32;
            assert_eq!(
                hle_system_parameters_info_for_dpi(
                    0x0068,
                    0,
                    (&mut lines as *mut u32).cast(),
                    0,
                    120
                ),
                1
            );
            assert_eq!(lines, 3);
            assert_eq!(hle_round_rect(ptr::null_mut(), 0, 0, 10, 10, 2, 2), 0);
            assert_eq!(
                hle_round_rect(0x10000 as *mut c_void, 0, 0, 10, 10, 2, 2),
                1
            );

            // Synthetic IStream exercising Reset / Read / Size
            #[repr(C)]
            struct FakeStream {
                vtbl: *const [usize; 14],
                data: [u8; 4],
                pos: usize,
            }
            #[cfg(target_arch = "x86_64")]
            unsafe extern "win64" fn fake_read(
                this: *mut c_void,
                pv: *mut c_void,
                cb: u32,
                pcb_read: *mut u32,
            ) -> i32 {
                let s = &mut *this.cast::<FakeStream>();
                let n = (cb as usize).min(s.data.len().saturating_sub(s.pos));
                ptr::copy_nonoverlapping(s.data.as_ptr().add(s.pos), pv.cast::<u8>(), n);
                s.pos += n;
                if !pcb_read.is_null() {
                    *pcb_read = n as u32;
                }
                S_OK
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe extern "system" fn fake_read(
                this: *mut c_void,
                pv: *mut c_void,
                cb: u32,
                pcb_read: *mut u32,
            ) -> i32 {
                let s = &mut *this.cast::<FakeStream>();
                let n = (cb as usize).min(s.data.len().saturating_sub(s.pos));
                ptr::copy_nonoverlapping(s.data.as_ptr().add(s.pos), pv.cast::<u8>(), n);
                s.pos += n;
                if !pcb_read.is_null() {
                    *pcb_read = n as u32;
                }
                S_OK
            }
            #[cfg(target_arch = "x86_64")]
            unsafe extern "win64" fn fake_seek(
                this: *mut c_void,
                mov: i64,
                origin: u32,
                _out: *mut u64,
            ) -> i32 {
                let s = &mut *this.cast::<FakeStream>();
                if origin == 0 && mov >= 0 {
                    s.pos = (mov as usize).min(s.data.len());
                }
                S_OK
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe extern "system" fn fake_seek(
                this: *mut c_void,
                mov: i64,
                origin: u32,
                _out: *mut u64,
            ) -> i32 {
                let s = &mut *this.cast::<FakeStream>();
                if origin == 0 && mov >= 0 {
                    s.pos = (mov as usize).min(s.data.len());
                }
                S_OK
            }
            #[cfg(target_arch = "x86_64")]
            unsafe extern "win64" fn fake_stat(
                this: *mut c_void,
                statstg: *mut u8,
                _flag: u32,
            ) -> i32 {
                let s = &*this.cast::<FakeStream>();
                ptr::write_bytes(statstg, 0, 80);
                ptr::write_unaligned(statstg.add(16).cast::<u64>(), s.data.len() as u64);
                S_OK
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe extern "system" fn fake_stat(
                this: *mut c_void,
                statstg: *mut u8,
                _flag: u32,
            ) -> i32 {
                let s = &*this.cast::<FakeStream>();
                ptr::write_bytes(statstg, 0, 80);
                ptr::write_unaligned(statstg.add(16).cast::<u64>(), s.data.len() as u64);
                S_OK
            }
            let mut vtbl = [0usize; 14];
            vtbl[3] = fake_read as *const () as usize;
            vtbl[5] = fake_seek as *const () as usize;
            vtbl[12] = fake_stat as *const () as usize;
            let mut stream = FakeStream {
                vtbl: &vtbl,
                data: [1, 2, 3, 4],
                pos: 2,
            };
            let pstm = (&mut stream as *mut FakeStream).cast::<c_void>();
            let mut sz = 0u64;
            assert_eq!(hle_istream_size(pstm, &mut sz), S_OK);
            assert_eq!(sz, 4);
            assert_eq!(hle_istream_reset(pstm), S_OK);
            let mut out = [0u8; 4];
            assert_eq!(hle_istream_read(pstm, out.as_mut_ptr().cast(), 4), S_OK);
            assert_eq!(out, [1, 2, 3, 4]);
            assert_eq!(hle_istream_read(pstm, out.as_mut_ptr().cast(), 1), E_FAIL);

            let clsid = crate::d3d12_com::Guid::new(0, 0, 0, [0; 8]);
            let mut mqi = [0u8; 24];
            ptr::write_unaligned(mqi.as_mut_ptr().add(8).cast::<usize>(), 0xDEAD);
            assert_eq!(
                hle_co_create_instance_ex(
                    &clsid,
                    ptr::null_mut(),
                    1,
                    ptr::null(),
                    1,
                    mqi.as_mut_ptr().cast()
                ),
                REGDB_E_CLASSNOTREG_HR
            );
            assert_eq!(ptr::read_unaligned(mqi.as_ptr().add(8).cast::<usize>()), 0);
            assert_eq!(
                ptr::read_unaligned(mqi.as_ptr().add(16).cast::<i32>()),
                REGDB_E_CLASSNOTREG_HR
            );
            assert_eq!(hle_crt_telli64(-1), -1);
            assert_eq!(
                classify_export("user32.dll", "EndMenu"),
                Some(ImportResolution::HleImplemented)
            );
            assert_eq!(
                classify_export("powrprof.dll", "SetSuspendState"),
                Some(ImportResolution::HleImplemented)
            );
            assert_eq!(hle_end_menu(), 1);
            assert_eq!(hle_set_suspend_state(0, 0, 0), 0);
            let mut timeouts = [9u32; 5];
            assert_eq!(
                hle_get_comm_timeouts(0x10001 as *mut c_void, &mut timeouts),
                1
            );
            assert_eq!(timeouts, [0u32; 5]);
            let mut name_len = 8u32;
            let mut name_buf = [0x41u8; 8];
            assert_eq!(
                hle_reg_enum_value_a(
                    0x10001 as *mut c_void,
                    0,
                    name_buf.as_mut_ptr(),
                    &mut name_len,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                259
            );
            assert_eq!(name_len, 0);
            let mut sub_keys = 7u32;
            let mut values = 5u32;
            assert_eq!(
                hle_reg_query_info_key_a(
                    0x10001 as *mut c_void,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut sub_keys,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut values,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ERROR_SUCCESS
            );
            assert_eq!((sub_keys, values), (0, 0));
        }
    }

    #[test]
    fn entry319_3d_gpu_gui_exports_behave_safely() {
        unsafe {
            assert_eq!(hle_change_display_settings_a(ptr::null(), 0), 0);
            assert_eq!(
                hle_child_window_from_point_ex(0x12345 as *mut c_void, 5, 5, 0),
                0x12345 as *mut c_void
            );
            assert_eq!(hle_is_window_unicode(0x12345 as *mut c_void), 1);
            assert_eq!(hle_is_window_unicode(ptr::null_mut()), 0);
            let mut text: Vec<u16> = "Hello3D!".encode_utf16().collect();
            assert_eq!(
                hle_char_lower_buff_w(text.as_mut_ptr(), text.len() as u32),
                8
            );
            assert_eq!(String::from_utf16_lossy(&text), "hello3d!");
            assert_eq!(
                hle_copy_enh_meta_file_w(ptr::null_mut(), ptr::null()),
                ptr::null_mut()
            );
            assert_eq!(
                hle_stretch_blt(
                    0x10001 as *mut c_void,
                    0,
                    0,
                    10,
                    10,
                    0x10002 as *mut c_void,
                    0,
                    0,
                    10,
                    10,
                    0
                ),
                1
            );
            assert_eq!(
                hle_dns_service_resolve(ptr::null(), ptr::null_mut()),
                ERROR_NOT_SUPPORTED
            );
            assert_eq!(
                hle_dns_service_browse(ptr::null(), ptr::null_mut()),
                ERROR_NOT_SUPPORTED
            );
            assert_eq!(
                hle_dns_service_browse_cancel(ptr::null_mut()),
                ERROR_SUCCESS
            );
            assert_eq!(
                hle_dns_service_resolve_cancel(ptr::null_mut()),
                ERROR_SUCCESS
            );
            assert_eq!(hle_crt_resetstkoflw(), 1);
            assert_eq!(hle_crt_llrintf(2.6), 3);
            assert_eq!(hle_crt_llrint(-2.5), -2);
            assert_eq!(hle_crt_lroundf(2.5), 3);
            assert_eq!(hle_crt_llroundf(-2.5), -3);
            assert_eq!(hle_crt_llround(3.7), 4);
            assert_eq!(hle_crt_logbf(8.0), 3.0);
            assert_eq!(hle_crt_fpclass(0.0), 0x0040);
            assert_eq!(hle_crt_fpclass(f64::INFINITY), 0x0200);
            assert_eq!(hle_crt_fesetround(0x0300), 0);
            assert_eq!(hle_crt_fegetround(), 0x0300);
            assert_eq!(hle_crt_fesetround(0), 0);
            assert_eq!(hle_crt_clearfp(), 0);
            assert_eq!(hle_crt_atoi64(c"  -42099".as_ptr().cast::<u8>()), -42099);
            assert_eq!(hle_crt_wpopen(ptr::null(), ptr::null()), ptr::null_mut());
            assert!(!hle_crt_get_wide_winmain_command_line().is_null());
            assert!(hle_co_add_ref_server_process() >= 1);
            let _ = hle_co_release_server_process();
            assert_eq!(hle_co_resume_class_objects(), S_OK);
            assert_eq!(hle_co_revoke_class_object(1), S_OK);
            let path: Vec<u16> = "T:\\mesh.glb\0".encode_utf16().collect();
            let pidl = hle_il_create_from_path_w(path.as_ptr());
            assert!(!pidl.is_null());
            let mut out = [0u16; 32];
            assert_eq!(
                hle_sh_get_path_from_id_list_ex(pidl, out.as_mut_ptr(), 32, 0),
                1
            );
            let end = out.iter().position(|&c| c == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&out[..end]), "T:\\mesh.glb");
            hle_il_free(pidl);
            let mut key = [0xAAu8; 20];
            assert_eq!(
                hle_ps_get_property_key_from_name(ptr::null(), key.as_mut_ptr()),
                E_FAIL
            );
            assert_eq!(key, [0u8; 20]);
            assert_eq!(hle_rtl_dll_shutdown_in_progress(), 0);
            let mut sbuf = [0x41u16; 4];
            assert_eq!(
                hle_load_string_w(ptr::null_mut(), 101, sbuf.as_mut_ptr(), 4),
                0
            );
            assert_eq!(sbuf[0], 0);
            assert_eq!(
                crate::resolver::resolve_ordinal_symbol("d2d1.dll", 1),
                Some("D2D1CreateFactory")
            );
            assert_eq!(
                crate::resolver::resolve_ordinal_symbol("shell32.dll", 155),
                Some("ILFree")
            );
            assert_eq!(
                crate::resolver::resolve_ordinal_symbol("shell32.dll", 190),
                Some("ILCreateFromPathW")
            );
        }
    }

    #[test]
    fn entry707_co_get_malloc_returns_working_imalloc() {
        let mut malloc: *mut c_void = ptr::null_mut();
        // SAFETY: Stack pointers are valid writable memory and `malloc` points to our static vtable.
        unsafe {
            assert_eq!(hle_co_get_malloc(MEMCTX_TASK, ptr::null_mut()), E_POINTER);
            assert_eq!(hle_co_get_malloc(2, &mut malloc), E_INVALIDARG_HR);
            assert!(malloc.is_null());
            assert_eq!(hle_co_get_malloc(MEMCTX_TASK, &mut malloc), S_OK);
            assert!(!malloc.is_null());

            let mut qi_out: *mut c_void = ptr::null_mut();
            assert_eq!(
                imalloc_query_interface(malloc, IID_IMALLOC_BYTES.as_ptr(), &mut qi_out),
                S_OK
            );
            assert_eq!(qi_out, malloc);
            assert_eq!(
                imalloc_query_interface(malloc, IID_IUNKNOWN_BYTES.as_ptr(), &mut qi_out),
                S_OK
            );
            assert_eq!(imalloc_add_ref(malloc), 1);
            assert_eq!(imalloc_release(malloc), 1);

            let p = imalloc_alloc(malloc, 64);
            assert!(!p.is_null());
            assert_eq!(imalloc_did_alloc(malloc, p), 1);
            assert_eq!(imalloc_did_alloc(malloc, ptr::null_mut()), -1);
            assert_eq!(imalloc_get_size(malloc, p), 64);
            ptr::write_bytes(p.cast::<u8>(), 0x5A, 64);

            let p2 = imalloc_realloc(malloc, p, 128);
            assert!(!p2.is_null());
            assert_eq!(imalloc_get_size(malloc, p2), 128);
            assert_eq!(ptr::read(p2.cast::<u8>().add(63)), 0x5A);
            assert_eq!(ptr::read(p2.cast::<u8>().add(64)), 0x00);

            imalloc_heap_minimize(malloc);
            imalloc_free(malloc, p2);
            assert_eq!(imalloc_did_alloc(malloc, p2), 0);
        }
    }
}
