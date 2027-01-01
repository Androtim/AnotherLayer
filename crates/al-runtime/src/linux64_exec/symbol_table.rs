//! Symbol table dispatch and pre-emit HLE catalog for `linux64_exec`.

use super::*;

// ---- Symbol Table Dispatch ----

// ---- Entry #336: Sandboxed AF_UNIX Winsock Wrappers ----

unsafe extern "win64" fn hle_ws2_bind_entry336(s: usize, name: *const u8, namelen: i32) -> i32 {
    if !name.is_null() && namelen >= 2 {
        let raw = std::slice::from_raw_parts(name, (namelen as usize).min(110));
        if let Some(path) = al_hle::winsock_sandbox::parse_sockaddr_un_path(raw) {
            let Some(env) = LinuxExecEnv::get_env() else {
                return SOCKET_ERROR;
            };
            return env.winsock.bind_unix_path(s as u64, &path, &env.recorder);
        }
    }
    hle_ws2_bind(s, name, namelen)
}

unsafe extern "win64" fn hle_ws2_connect_entry336(s: usize, name: *const u8, namelen: i32) -> i32 {
    if !name.is_null() && namelen >= 2 {
        let raw = std::slice::from_raw_parts(name, (namelen as usize).min(110));
        if let Some(path) = al_hle::winsock_sandbox::parse_sockaddr_un_path(raw) {
            let Some(env) = LinuxExecEnv::get_env() else {
                return SOCKET_ERROR;
            };
            return env
                .winsock
                .connect_unix_path(s as u64, &path, &env.recorder);
        }
    }
    hle_ws2_connect(s, name, namelen)
}

unsafe extern "win64" fn hle_ws2_accept_entry336(s: usize, addr: *mut u8, len: *mut i32) -> usize {
    let mut exited_code = None;
    let mut is_unix = false;
    let res = {
        let Some(env) = LinuxExecEnv::get_env() else {
            return INVALID_SOCKET as usize;
        };
        if let Some(code) = process_exit_code_if_exited(&env) {
            exited_code = Some(code);
            INVALID_SOCKET as usize
        } else if env.winsock.socket_family(s as u64) == Some(al_hle::winsock_sandbox::AF_UNIX) {
            is_unix = true;
            let out = match env.winsock.accept(s as u64, &env.recorder) {
                Ok((accepted, _)) => {
                    if !addr.is_null() && !len.is_null() && *len >= 2 {
                        let cap = (*len as usize).min(110);
                        let out = std::slice::from_raw_parts_mut(addr, cap);
                        let path = env.winsock.bound_unix_path(accepted).unwrap_or_default();
                        if let Some(written) =
                            al_hle::winsock_sandbox::write_sockaddr_un_path(out, &path)
                        {
                            *len = written as i32;
                        }
                    }
                    accepted as usize
                }
                Err(_) => INVALID_SOCKET as usize,
            };
            if let Some(code) = process_exit_code_if_exited(&env) {
                exited_code = Some(code);
            }
            out
        } else {
            INVALID_SOCKET as usize
        }
    };
    if let Some(code) = exited_code {
        exit_current_guest_thread(code);
    }
    if is_unix {
        return res;
    }
    hle_ws2_accept(s, addr, len)
}

#[repr(C)]
pub(super) struct WsaBufEntry539 {
    pub(super) len: u32,
    pub(super) buf: *mut u8,
}

type LpConditionProcEntry539 = unsafe extern "win64" fn(
    lp_caller_id: *const WsaBufEntry539,
    lp_caller_data: *const WsaBufEntry539,
    lp_sqos: *mut c_void,
    lp_gqos: *mut c_void,
    lp_callee_id: *const WsaBufEntry539,
    lp_callee_data: *const WsaBufEntry539,
    g: *mut u32,
    dw_callback_data: usize,
) -> i32;

pub(super) unsafe extern "win64" fn hle_ws2_wsa_accept_entry539(
    s: usize,
    addr: *mut u8,
    len: *mut i32,
    lpfn_condition: usize,
    callback_data: usize,
) -> usize {
    let mut peer_scratch = [0u8; 128];
    let mut peer_len = peer_scratch.len() as i32;
    let use_scratch = lpfn_condition != 0 && (addr.is_null() || len.is_null());
    let out_addr = if use_scratch {
        peer_scratch.as_mut_ptr()
    } else {
        addr
    };
    let out_len = if use_scratch { &mut peer_len } else { len };
    let accepted = hle_ws2_accept_entry336(s, out_addr, out_len);
    if accepted == INVALID_SOCKET as usize || lpfn_condition == 0 {
        return accepted;
    }
    let caller_len = if !out_len.is_null() && *out_len > 0 {
        (*out_len as u32).min(128)
    } else {
        0
    };
    let caller_id = WsaBufEntry539 {
        len: caller_len,
        buf: out_addr,
    };
    let empty_buf = WsaBufEntry539 {
        len: 0,
        buf: ptr::null_mut(),
    };
    let mut group: u32 = 0;
    let cond_fn: LpConditionProcEntry539 = std::mem::transmute(lpfn_condition);
    let decision = cond_fn(
        &caller_id,
        &empty_buf,
        ptr::null_mut(),
        ptr::null_mut(),
        &empty_buf,
        &empty_buf,
        &mut group,
        callback_data,
    );
    const CF_ACCEPT: i32 = 0;
    const CF_REJECT: i32 = 1;
    if decision == CF_ACCEPT {
        return accepted;
    }
    let _ = hle_ws2_closesocket(accepted);
    if let Some(env) = LinuxExecEnv::get_env() {
        let wsa_err = if decision == CF_REJECT {
            10061 // WSAECONNREFUSED
        } else {
            11002 // WSATRY_AGAIN (CF_DEFER)
        };
        env.winsock.set_last_error(wsa_err);
    }
    INVALID_SOCKET as usize
}

unsafe extern "win64" fn hle_ws2_getsockname_entry336(
    s: usize,
    addr: *mut u8,
    len: *mut i32,
) -> i32 {
    if let Some(env) = LinuxExecEnv::get_env() {
        if env.winsock.socket_family(s as u64) == Some(al_hle::winsock_sandbox::AF_UNIX) {
            if !addr.is_null() && !len.is_null() && *len >= 2 {
                let cap = (*len as usize).min(110);
                let out = std::slice::from_raw_parts_mut(addr, cap);
                let path = env.winsock.bound_unix_path(s as u64).unwrap_or_default();
                if let Some(written) = al_hle::winsock_sandbox::write_sockaddr_un_path(out, &path) {
                    *len = written as i32;
                }
            }
            env.winsock.set_last_error(0);
            return 0;
        }
    }
    hle_ws2_getsockname(s, addr, len)
}

// ---- Entry #341: Non-reentrant WndProc lifecycle dispatch guards (winit 0.30 RefCell safety) ----

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_create_window_ex_w_entry341(
    ex_style: u32,
    class_name: *const u16,
    window_name: *const u16,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    h_parent: *mut c_void,
    h_menu: *mut c_void,
    h_instance: *mut c_void,
    lp_param: *mut c_void,
) -> *mut c_void {
    let _guard = al_hle::window::WndProcDispatchGuard::enter();
    hle_create_window_ex_w(
        ex_style,
        class_name,
        window_name,
        style,
        x,
        y,
        width,
        height,
        h_parent,
        h_menu,
        h_instance,
        lp_param,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_create_window_ex_a_entry341(
    ex_style: u32,
    class_name: *const u8,
    window_name: *const u8,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    h_parent: *mut c_void,
    h_menu: *mut c_void,
    h_instance: *mut c_void,
    lp_param: *mut c_void,
) -> *mut c_void {
    let _guard = al_hle::window::WndProcDispatchGuard::enter();
    hle_create_window_ex_a(
        ex_style,
        class_name,
        window_name,
        style,
        x,
        y,
        width,
        height,
        h_parent,
        h_menu,
        h_instance,
        lp_param,
    )
}

unsafe extern "win64" fn hle_dispatch_message_w_entry341(lp_msg: *const Win64Msg) -> isize {
    let _guard = al_hle::window::WndProcDispatchGuard::enter();
    hle_dispatch_message_w(lp_msg)
}

unsafe extern "win64" fn hle_dispatch_message_a_entry341(lp_msg: *const Win64Msg) -> isize {
    let _guard = al_hle::window::WndProcDispatchGuard::enter();
    hle_dispatch_message_a(lp_msg)
}

unsafe extern "win64" fn hle_send_message_w_entry341(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> isize {
    if al_hle::window::is_in_wndproc_dispatch()
        && al_hle::window::should_defer_wndproc_lifecycle_message(msg)
    {
        if let Some(env) = LinuxExecEnv::get_env() {
            let _ = env
                .windows
                .post_message(hwnd as usize as u64, msg, wparam, lparam as u64);
            return 0;
        }
    }
    let _guard = al_hle::window::WndProcDispatchGuard::enter();
    hle_send_message_w(hwnd, msg, wparam, lparam)
}

unsafe extern "win64" fn hle_send_message_a_entry341(
    hwnd: *mut c_void,
    msg: u32,
    wparam: u64,
    lparam: i64,
) -> isize {
    if al_hle::window::is_in_wndproc_dispatch()
        && al_hle::window::should_defer_wndproc_lifecycle_message(msg)
    {
        if let Some(env) = LinuxExecEnv::get_env() {
            let _ = env
                .windows
                .post_message(hwnd as usize as u64, msg, wparam, lparam as u64);
            return 0;
        }
    }
    let _guard = al_hle::window::WndProcDispatchGuard::enter();
    hle_send_message_a(hwnd, msg, wparam, lparam)
}

// ---- Entry #390: Real child HWNDs for CreateStatusWindowW / CreateToolbarEx ----

unsafe extern "win64" fn hle_create_status_window_w_entry390(
    style: u32,
    lpsz_text: *const u16,
    hwnd_parent: *mut c_void,
    w_id: usize,
) -> *mut c_void {
    let cls: Vec<u16> = "msctls_statusbar32\0".encode_utf16().collect();
    hle_create_window_ex_w(
        0,
        cls.as_ptr(),
        lpsz_text,
        style | 0x4000_0000, // WS_CHILD
        0,
        0,
        0,
        22,
        hwnd_parent,
        w_id as *mut c_void,
        ptr::null_mut(),
        ptr::null_mut(),
    )
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_create_toolbar_ex_entry390(
    hwnd: *mut c_void,
    ws: u32,
    w_id: usize,
    _n_bitmaps: i32,
    _h_bm_inst: *mut c_void,
    _w_bm_id: usize,
    _lp_buttons: *const c_void,
    _i_num_buttons: i32,
    _dx_button: i32,
    _dy_button: i32,
    _dx_bitmap: i32,
    _dy_bitmap: i32,
    _u_struct_size: u32,
) -> *mut c_void {
    let cls: Vec<u16> = "ToolbarWindow32\0".encode_utf16().collect();
    let empty: [u16; 1] = [0];
    hle_create_window_ex_w(
        0,
        cls.as_ptr(),
        empty.as_ptr(),
        ws | 0x4000_0000, // WS_CHILD
        0,
        0,
        0,
        28,
        hwnd,
        w_id as *mut c_void,
        ptr::null_mut(),
        ptr::null_mut(),
    )
}

unsafe extern "win64" fn hle_set_window_placement_entry390(
    hwnd: *mut c_void,
    lpwndpl: *const c_void,
) -> i32 {
    let Some(base_fn) =
        al_hle::win64_os_ext::lookup_win64_os_export("user32.dll", "SetWindowPlacement")
    else {
        return 0;
    };
    let func: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32 =
        std::mem::transmute(base_fn as usize);
    let ret = func(hwnd, lpwndpl);
    if ret != 0 {
        if let Some(env) = LinuxExecEnv::get_env() {
            let h = hwnd as usize as u64;
            if let Some(st) = env.windows.window_state(h).filter(|st| !st.destroyed) {
                al_hle::win64_os_ext::default_os_ext()
                    .godot_user32_final_n_z
                    .note_window_visibility(h, st.visible);
                let mut dirty = env
                    .dirty_paint_hwnds
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if st.visible && !st.minimized {
                    dirty.insert(h);
                } else {
                    dirty.remove(&h);
                }
            }
        }
    }
    ret
}

// ---- Entry #346: Named pipe creation/disconnect tracking for ConnectNamedPipe wait semantics ----

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_create_named_pipe_w_entry346(
    name: *const u16,
    open_mode: u32,
    pipe_mode: u32,
    max_instances: u32,
    out_buf: u32,
    in_buf: u32,
    default_timeout: u32,
    sec_attrs: *mut c_void,
) -> *mut c_void {
    let h = hle_create_named_pipe_w(
        name,
        open_mode,
        pipe_mode,
        max_instances,
        out_buf,
        in_buf,
        default_timeout,
        sec_attrs,
    );
    let hv = h as usize;
    if hv != 0 && hv != usize::MAX {
        al_hle::win64_os_ext::default_os_ext()
            .godot_kernel32_final
            .record_pipe_created(hv as u64, pipe_mode);
    }
    h
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn hle_create_named_pipe_a_entry346(
    name: *const u8,
    open_mode: u32,
    pipe_mode: u32,
    max_instances: u32,
    out_buf: u32,
    in_buf: u32,
    default_timeout: u32,
    sec_attrs: *mut c_void,
) -> *mut c_void {
    let h = hle_create_named_pipe_a(
        name,
        open_mode,
        pipe_mode,
        max_instances,
        out_buf,
        in_buf,
        default_timeout,
        sec_attrs,
    );
    let hv = h as usize;
    if hv != 0 && hv != usize::MAX {
        al_hle::win64_os_ext::default_os_ext()
            .godot_kernel32_final
            .record_pipe_created(hv as u64, pipe_mode);
    }
    h
}

unsafe extern "win64" fn hle_disconnect_named_pipe_entry346(named_pipe: *mut c_void) -> i32 {
    let hv = named_pipe as usize;
    if hv != 0 && hv != usize::MAX {
        al_hle::win64_os_ext::default_os_ext()
            .godot_kernel32_final
            .notify_pipe_disconnected(hv as u64);
    }
    hle_disconnect_named_pipe(named_pipe)
}

pub(super) fn hle_crt_data_addr_for(env: &LinuxExecEnv, sym_name: &str) -> Option<u64> {
    let ptr: usize = match sym_name {
        "_commode" => (&raw const *env.crt_data.commode) as usize,
        "_fmode" => (&raw const *env.crt_data.fmode) as usize,
        "_acmdln" => (&raw const *env.crt_data.acmdln) as usize,
        "_wcmdln" => (&raw const *env.crt_data.wcmdln) as usize,
        "__argc" => (&raw const *env.crt_data.argc) as usize,
        "__argv" => (&raw const *env.crt_data.argv) as usize,
        "__wargv" => (&raw const *env.crt_data.wargv) as usize,
        "_pgmptr" => (&raw const *env.crt_data.pgmptr) as usize,
        "_wpgmptr" => (&raw const *env.crt_data.wpgmptr) as usize,
        "_environ" | "__initenv" => (&raw const *env.crt_data.environ) as usize,
        "_wenviron" | "__winitenv" => (&raw const *env.crt_data.wenviron) as usize,
        "_iob" => env.crt_data.iob.as_ptr() as usize,
        "_daylight" => (&raw const *env.crt_data.daylight) as usize,
        "_dstbias" => (&raw const *env.crt_data.dstbias) as usize,
        "_timezone" => (&raw const *env.crt_data.timezone) as usize,
        "_tzname" => env.crt_data.tzname.as_ptr() as usize,
        "__mb_cur_max" => (&raw const *env.crt_data.mb_cur_max) as usize,
        _ => return None,
    };
    Some(ptr as u64)
}

pub(super) fn hle_target_addr_for(
    _env: &LinuxExecEnv,
    canonical_dll: &str,
    sym_name: &str,
) -> Option<u64> {
    hle_target_addr_for_symbol(canonical_dll, sym_name)
}

pub(super) fn hle_target_addr_for_symbol(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleA") => {
            hle_get_module_handle_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleW") => {
            hle_get_module_handle_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleExA") => {
            hle_get_module_handle_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleHandleExW") => {
            hle_get_module_handle_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleFileNameA") => {
            hle_get_module_file_name_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetModuleFileNameW") => {
            hle_get_module_file_name_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LoadLibraryA") => {
            hle_load_library_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LoadLibraryW") => {
            hle_load_library_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LoadLibraryExA") => {
            hle_load_library_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LoadLibraryExW") => {
            hle_load_library_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeLibrary") => {
            hle_free_library as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcAddress") => {
            hle_get_proc_address as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ResolveDelayLoadedAPI") => {
            hle_resolve_delay_loaded_api as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCommandLineA") => {
            hle_get_command_line_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCommandLineW") => {
            hle_get_command_line_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetEnvironmentVariableA") => {
            hle_get_environment_variable_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetEnvironmentVariableW") => {
            hle_get_environment_variable_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetEnvironmentVariableA") => {
            hle_set_environment_variable_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetEnvironmentVariableW") => {
            hle_set_environment_variable_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetEnvironmentStringsW") => {
            hle_get_environment_strings_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeEnvironmentStringsW") => {
            hle_free_environment_strings_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetEnvironmentStrings" | "GetEnvironmentStringsA") => {
            hle_get_environment_strings_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeEnvironmentStringsA") => {
            hle_free_environment_strings_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetLastError")
        | ("ntdll.dll", "RtlGetLastWin32Error") => hle_get_last_error as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "SetLastError")
        | ("ntdll.dll", "RtlSetLastWin32Error") => hle_set_last_error as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentProcess") => {
            hle_get_current_process as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentProcessId") => {
            hle_get_current_process_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentThread") => {
            hle_get_current_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentThreadId") => {
            hle_get_current_thread_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ExitProcess") => {
            hle_exit_process as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TerminateProcess") => {
            hle_terminate_process as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ExitThread") => hle_exit_thread as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "OpenProcess") => {
            hle_open_process as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetHandleInformation") => {
            hle_get_handle_information as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcessAffinityMask") => {
            hle_get_process_affinity_mask as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetProcessAffinityMask") => {
            hle_set_process_affinity_mask as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetStartupInfoA") => {
            hle_get_startup_info_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetStartupInfoW") => {
            hle_get_startup_info_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateThread") => {
            hle_create_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SuspendThread") => {
            hle_suspend_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ResumeThread") => {
            hle_resume_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadPriority") => {
            hle_get_thread_priority as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadPriority") => {
            hle_set_thread_priority as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadContext") => {
            hle_get_thread_context as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadContext") => {
            hle_set_thread_context as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsDBCSLeadByteEx") => {
            hle_is_dbcs_lead_byte_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadId") => {
            hle_get_thread_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetExitCodeThread") => {
            hle_get_exit_code_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateEventW") => {
            hle_create_event_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateEventA") => {
            hle_create_event_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetEvent") => hle_set_event as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "ResetEvent") => hle_reset_event as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "CreateMutexW") => {
            hle_create_mutex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateMutexA") => {
            hle_create_mutex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateMutexExW") => {
            hle_create_mutex_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateMutexExA") => {
            hle_create_mutex_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OpenMutexW") => hle_open_mutex_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "OpenMutexA") => hle_open_mutex_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "ReleaseMutex") => {
            hle_release_mutex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeSListHead")
        | ("ntdll.dll", "RtlInitializeSListHead") => {
            hle_initialize_slist_head as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InterlockedPushEntrySList")
        | ("ntdll.dll", "RtlInterlockedPushEntrySList") => {
            hle_interlocked_push_entry_slist as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InterlockedPopEntrySList")
        | ("ntdll.dll", "RtlInterlockedPopEntrySList") => {
            hle_interlocked_pop_entry_slist as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InterlockedFlushSList")
        | ("ntdll.dll", "RtlInterlockedFlushSList") => {
            hle_interlocked_flush_slist as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryDepthSList")
        | ("ntdll.dll", "RtlQueryDepthSList") => hle_query_depth_slist as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "lstrlenW") => hle_lstrlen_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "lstrlenA") => hle_lstrlen_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "CreateSemaphoreW") => {
            hle_create_semaphore_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateSemaphoreA") => {
            hle_create_semaphore_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateSemaphoreExW") => {
            hle_create_semaphore_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReleaseSemaphore") => {
            hle_release_semaphore as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateWaitableTimerExW") => {
            hle_create_waitable_timer_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateWaitableTimerW") => {
            hle_create_waitable_timer_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetWaitableTimerEx") => {
            hle_set_waitable_timer_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetWaitableTimer") => {
            hle_set_waitable_timer as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CancelWaitableTimer") => {
            hle_cancel_waitable_timer as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WaitForSingleObject" | "WaitForSingleObjectEx") => {
            hle_wait_for_single_object as *const () as usize
        }
        (
            "kernel32.dll" | "kernelbase.dll",
            "WaitForMultipleObjects" | "WaitForMultipleObjectsEx",
        ) => hle_wait_for_multiple_objects as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "RegisterWaitForSingleObject") => {
            hle_register_wait_for_single_object as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "UnregisterWait") => {
            hle_unregister_wait as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "UnregisterWaitEx") => {
            hle_unregister_wait_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeSRWLock")
        | ("ntdll.dll", "RtlInitializeSRWLock") => hle_initialize_srw_lock as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "AcquireSRWLockExclusive")
        | ("ntdll.dll", "RtlAcquireSRWLockExclusive") => {
            hle_acquire_srw_lock_exclusive as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TryAcquireSRWLockExclusive")
        | ("ntdll.dll", "RtlTryAcquireSRWLockExclusive") => {
            hle_try_acquire_srw_lock_exclusive as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReleaseSRWLockExclusive")
        | ("ntdll.dll", "RtlReleaseSRWLockExclusive") => {
            hle_release_srw_lock_exclusive as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "AcquireSRWLockShared")
        | ("ntdll.dll", "RtlAcquireSRWLockShared") => {
            hle_acquire_srw_lock_shared as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TryAcquireSRWLockShared")
        | ("ntdll.dll", "RtlTryAcquireSRWLockShared") => {
            hle_try_acquire_srw_lock_shared as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReleaseSRWLockShared")
        | ("ntdll.dll", "RtlReleaseSRWLockShared") => {
            hle_release_srw_lock_shared as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeConditionVariable")
        | ("ntdll.dll", "RtlInitializeConditionVariable") => {
            hle_initialize_condition_variable as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SleepConditionVariableSRW")
        | ("ntdll.dll", "RtlSleepConditionVariableSRW") => {
            hle_sleep_condition_variable_srw as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SleepConditionVariableCS") => {
            hle_sleep_condition_variable_cs as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WakeConditionVariable")
        | ("ntdll.dll", "RtlWakeConditionVariable") => {
            hle_wake_condition_variable as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WakeAllConditionVariable")
        | ("ntdll.dll", "RtlWakeAllConditionVariable") => {
            hle_wake_all_condition_variable as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WaitOnAddress") => {
            hle_wait_on_address as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WakeByAddressSingle") => {
            hle_wake_by_address_single as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WakeByAddressAll") => {
            hle_wake_by_address_all as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeCriticalSection")
        | ("ntdll.dll", "RtlInitializeCriticalSection") => hle_init_crit_sec as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "InitializeCriticalSectionAndSpinCount") => {
            hle_init_crit_sec_spin as *const () as usize
        }
        ("ntdll.dll", "RtlInitializeCriticalSectionAndSpinCount") => {
            hle_rtl_init_crit_sec_spin as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitializeCriticalSectionEx") => {
            hle_init_crit_sec_ex as *const () as usize
        }
        ("ntdll.dll", "RtlInitializeCriticalSectionEx") => {
            hle_rtl_init_crit_sec_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "EnterCriticalSection")
        | ("ntdll.dll", "RtlEnterCriticalSection") => hle_enter_crit_sec as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "TryEnterCriticalSection")
        | ("ntdll.dll", "RtlTryEnterCriticalSection") => {
            hle_try_enter_crit_sec as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LeaveCriticalSection")
        | ("ntdll.dll", "RtlLeaveCriticalSection") => hle_leave_crit_sec as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "DeleteCriticalSection")
        | ("ntdll.dll", "RtlDeleteCriticalSection") => hle_delete_crit_sec as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "InitOnceInitialize") => {
            hle_init_once_initialize as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitOnceBeginInitialize") => {
            hle_init_once_begin_initialize as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitOnceComplete") => {
            hle_init_once_complete as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "InitOnceExecuteOnce") => {
            hle_init_once_execute_once as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TlsAlloc") => hle_tls_alloc as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "TlsFree") => hle_tls_free as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "TlsGetValue") => {
            hle_tls_get_value as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TlsSetValue") => {
            hle_tls_set_value as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FlsAlloc") => hle_fls_alloc as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "FlsFree") => hle_fls_free as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "FlsGetValue") => {
            hle_fls_get_value as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FlsSetValue") => {
            hle_fls_set_value as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadDescription") => {
            hle_set_thread_description as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetThreadDescription") => {
            hle_get_thread_description as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ConvertThreadToFiber") => {
            hle_convert_thread_to_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ConvertThreadToFiberEx") => {
            hle_convert_thread_to_fiber_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ConvertFiberToThread") => {
            hle_convert_fiber_to_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFiber") => {
            hle_create_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFiberEx") => {
            hle_create_fiber_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SwitchToFiber") => {
            hle_switch_to_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DeleteFiber") => {
            hle_delete_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentFiber") => {
            hle_get_current_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsThreadAFiber") => {
            hle_is_thread_a_fiber as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadStackGuarantee") => {
            hle_set_thread_stack_guarantee as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateToolhelp32Snapshot") => {
            hle_create_toolhelp32_snapshot as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "Module32FirstW") => {
            hle_module32_first_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "Module32NextW") => {
            hle_module32_next_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FormatMessageW") => {
            hle_format_message_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFiberData") => {
            hle_get_fiber_data as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualAlloc") => {
            hle_virtual_alloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualAlloc2") => {
            hle_virtual_alloc2 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualProtect") => {
            hle_virtual_protect as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualProtectEx") => {
            hle_virtual_protect_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualFree") => {
            hle_virtual_free as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualQuery") => {
            hle_virtual_query as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileMapping2") => {
            hle_create_file_mapping2 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileMappingW") => {
            hle_create_file_mapping_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileMappingA") => {
            hle_create_file_mapping_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileMappingFromApp") => {
            hle_create_file_mapping_from_app as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MapViewOfFile3") => {
            hle_map_view_of_file3 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MapViewOfFile") => {
            hle_map_view_of_file as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MapViewOfFileFromApp") => {
            hle_map_view_of_file_from_app as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "UnmapViewOfFile") => {
            hle_unmap_view_of_file as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "UnmapViewOfFile2") => {
            hle_unmap_view_of_file2 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FlushViewOfFile") => {
            hle_flush_view_of_file as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetProcessHeap") => {
            hle_get_process_heap as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapCreate") => hle_heap_create as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "HeapDestroy") => {
            hle_heap_destroy as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapAlloc") | ("ntdll.dll", "RtlAllocateHeap") => {
            hle_heap_alloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapReAlloc") | ("ntdll.dll", "RtlReAllocateHeap") => {
            hle_heap_realloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapFree") | ("ntdll.dll", "RtlFreeHeap") => {
            hle_heap_free as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapSize") | ("ntdll.dll", "RtlSizeHeap") => {
            hle_heap_size as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "HeapValidate") => {
            hle_heap_validate as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LocalAlloc" | "GlobalAlloc") => {
            hle_local_alloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LocalFree" | "GlobalFree") => {
            hle_local_free as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "LocalReAlloc" | "GlobalReAlloc") => {
            hle_local_realloc as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GlobalLock") => hle_global_lock as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GlobalUnlock") => {
            hle_global_unlock as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetStdHandle") => {
            hle_get_std_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileType") => {
            hle_get_file_type as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetConsoleOutputCP") => {
            hle_get_console_output_cp as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "AllocConsole") => {
            hle_alloc_console as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeConsole") => {
            hle_free_console as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateNamedPipeW") => {
            hle_create_named_pipe_w_entry346 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DuplicateHandle") => {
            hle_duplicate_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateIoCompletionPort") => {
            hle_create_io_completion_port as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "PostQueuedCompletionStatus") => {
            hle_post_queued_completion_status as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetQueuedCompletionStatus") => {
            hle_get_queued_completion_status as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetQueuedCompletionStatusEx") => {
            hle_get_queued_completion_status_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetOverlappedResult") => {
            hle_get_overlapped_result as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CancelIo") => hle_cancel_io as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "CancelIoEx") => hle_cancel_io_ex as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "ReadFileEx") => hle_read_file_ex as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetFileInformationByHandle") => {
            hle_get_file_information_by_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileInformationByHandleEx") => {
            hle_get_file_information_by_handle_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFileInformationByHandle") => {
            hle_set_file_information_by_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFileTime") => {
            hle_set_file_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RemoveDirectoryW") => {
            hle_remove_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RemoveDirectoryA") => {
            hle_remove_directory_a as *const () as usize
        }
        ("ntdll.dll", "NtReadFile") => hle_nt_read_file as *const () as usize,
        ("ntdll.dll", "NtWriteFile") => hle_nt_write_file as *const () as usize,
        ("ntdll.dll", "NtQueryInformationProcess") => {
            hle_nt_query_information_process as *const () as usize
        }
        ("ntdll.dll", "NtQueryDirectoryFile") => hle_nt_query_directory_file as *const () as usize,
        ("ntdll.dll", "NtQueryDirectoryFileEx") => {
            hle_nt_query_directory_file_ex as *const () as usize
        }
        ("ntdll.dll", "RtlNtStatusToDosError") => {
            hle_rtl_nt_status_to_dos_error as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetConsoleMode") => {
            hle_get_console_mode as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetConsoleMode") => {
            hle_set_console_mode as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WriteConsoleA") => {
            hle_write_console_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WriteConsoleW") => {
            hle_write_console_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileW") => {
            hle_create_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFile2") => {
            hle_create_file2 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateFileA") => {
            hle_create_file_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReadFile") => hle_read_file as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "WriteFile") => hle_write_file as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "FlushFileBuffers") => {
            hle_flush_file_buffers as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileSizeEx") => {
            hle_get_file_size_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileSize") => {
            hle_get_file_size as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFilePointerEx") => {
            hle_set_file_pointer_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFilePointer") => {
            hle_set_file_pointer as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CloseHandle") => {
            hle_close_handle as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesW") => {
            hle_get_file_attributes_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesA") => {
            hle_get_file_attributes_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesExW") => {
            hle_get_file_attributes_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFileAttributesExA") => {
            hle_get_file_attributes_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFileAttributesW") => {
            hle_set_file_attributes_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetFileAttributesA") => {
            hle_set_file_attributes_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileW") => {
            hle_find_first_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileA") => {
            hle_find_first_file_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileExW") => {
            hle_find_first_file_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindNextFileW") => {
            hle_find_next_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindNextFileA") => {
            hle_find_next_file_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindClose") => hle_find_close as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentDirectoryW") => {
            hle_get_current_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentDirectoryA") => {
            hle_get_current_directory_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetCurrentDirectoryW") => {
            hle_set_current_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetCurrentDirectoryA") => {
            hle_set_current_directory_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFullPathNameW") => {
            hle_get_full_path_name_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetFullPathNameA") => {
            hle_get_full_path_name_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetTempPathW") => {
            hle_get_temp_path_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetTempPathA") => {
            hle_get_temp_path_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DeleteFileW") => {
            hle_delete_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "DeleteFileA") => {
            hle_delete_file_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateDirectoryW") => {
            hle_create_directory_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateDirectoryA") => {
            hle_create_directory_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MoveFileW") => hle_move_file_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "MoveFileA") => hle_move_file_a as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "MoveFileExW") => {
            hle_move_file_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "MoveFileExA") => {
            hle_move_file_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReplaceFileW") => {
            hle_replace_file_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryPerformanceCounter") => {
            hle_query_performance_counter as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryPerformanceFrequency") => {
            hle_query_performance_frequency as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetTickCount64") => {
            hle_get_tick_count64 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetTickCount") => {
            hle_get_tick_count as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "Sleep") => hle_sleep as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "SleepEx") => hle_sleep_ex as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "SwitchToThread") => {
            hle_switch_to_thread as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemTimeAsFileTime") => {
            hle_get_system_time_as_file_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemTimePreciseAsFileTime") => {
            hle_get_system_time_precise_as_file_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemTimeAdjustment") => {
            hle_get_system_time_adjustment as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetSystemTime") => {
            hle_set_system_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueryThreadCycleTime") => {
            hle_query_thread_cycle_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemInfo" | "GetNativeSystemInfo") => {
            hle_get_system_info as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetLogicalProcessorInformationEx") => {
            hle_get_logical_processor_info_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentProcessorNumberEx") => {
            hle_get_current_processor_number_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsProcessorFeaturePresent") => {
            hle_is_processor_feature_present as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetVersionExW") => {
            hle_get_version_ex_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetVersionExA") => {
            hle_get_version_ex_a as *const () as usize
        }
        ("ntdll.dll", "RtlGetVersion") => hle_rtl_get_version as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "FlushInstructionCache") => {
            hle_flush_instruction_cache as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsDebuggerPresent") => {
            hle_is_debugger_present as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CheckRemoteDebuggerPresent") => {
            hle_check_remote_debugger_present as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OutputDebugStringA") => {
            hle_output_debug_string_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OutputDebugStringW") => {
            hle_output_debug_string_w as *const () as usize
        }
        (
            "kernel32.dll" | "kernelbase.dll" | "ntdll.dll",
            "EncodePointer" | "EncodeSystemPointer" | "RtlEncodePointer",
        ) => hle_encode_pointer as *const () as usize,
        (
            "kernel32.dll" | "kernelbase.dll" | "ntdll.dll",
            "DecodePointer" | "DecodeSystemPointer" | "RtlDecodePointer",
        ) => hle_decode_pointer as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "MultiByteToWideChar") => {
            hle_multi_byte_to_wide_char as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WideCharToMultiByte") => {
            hle_wide_char_to_multi_byte as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetACP") => hle_get_acp as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetOEMCP") => hle_get_oemcp as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "IsValidCodePage") => {
            hle_is_valid_code_page as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCPInfo") => hle_get_cp_info as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "IsValidLocaleName") => {
            hle_is_valid_locale_name as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlAddFunctionTable") => {
            hle_rtl_add_function_table as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlDeleteFunctionTable") => {
            hle_rtl_delete_function_table as *const () as usize
        }
        ("ntdll.dll", "RtlAddGrowableFunctionTable") => {
            hle_rtl_add_growable_function_table as *const () as usize
        }
        ("ntdll.dll", "RtlGrowFunctionTable") => hle_rtl_grow_function_table as *const () as usize,
        ("ntdll.dll", "RtlDeleteGrowableFunctionTable") => {
            hle_rtl_delete_growable_function_table as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlLookupFunctionEntry") => {
            hle_rtl_lookup_function_entry as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlVirtualUnwind") => {
            hle_rtl_virtual_unwind as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "AddVectoredExceptionHandler")
        | ("ntdll.dll", "RtlAddVectoredExceptionHandler") => {
            hle_add_vectored_exception_handler as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RemoveVectoredExceptionHandler")
        | ("ntdll.dll", "RtlRemoveVectoredExceptionHandler") => {
            hle_remove_vectored_exception_handler as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetUnhandledExceptionFilter") => {
            hle_set_unhandled_exception_filter as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "RaiseException") => {
            hle_raise_exception as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FormatMessageA") => {
            hle_format_message_a as *const () as usize
        }
        (
            "kernel32.dll" | "kernelbase.dll" | "ntdll.dll",
            "__chkstk" | "_chkstk" | "___chkstk_ms",
        ) => chkstk_stub_addr() as usize,
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlCaptureContext") => {
            hle_rtl_capture_context as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlUnwind") => {
            hle_rtl_unwind as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlUnwindEx") => {
            hle_rtl_unwind_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "__C_specific_handler") => {
            hle_c_specific_handler as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll" | "ntdll.dll", "RtlRestoreContext") => {
            hle_crt_ret_zero as *const () as usize
        }
        // USER32 & GDI32
        ("user32.dll", "RegisterClassW") => hle_register_class_w as *const () as usize,
        ("user32.dll", "RegisterClassExW") => hle_register_class_ex_w as *const () as usize,
        ("user32.dll", "RegisterClassA") => hle_register_class_a as *const () as usize,
        ("user32.dll", "RegisterClassExA") => hle_register_class_ex_a as *const () as usize,
        ("user32.dll", "UnregisterClassW") => hle_unregister_class_w as *const () as usize,
        ("user32.dll", "UnregisterClassA") => hle_unregister_class_a as *const () as usize,
        ("user32.dll", "CreateWindowExW") => hle_create_window_ex_w_entry341 as *const () as usize,
        ("user32.dll", "CreateWindowExA") => hle_create_window_ex_a_entry341 as *const () as usize,
        ("user32.dll", "DestroyWindow") => hle_destroy_window as *const () as usize,
        ("user32.dll", "IsWindow") => hle_is_window as *const () as usize,
        ("user32.dll", "ShowWindow") => hle_show_window as *const () as usize,
        ("user32.dll", "ShowWindowAsync") => hle_show_window_async as *const () as usize,
        ("user32.dll", "UpdateWindow") => hle_update_window as *const () as usize,
        ("user32.dll", "SetWindowTextW") => hle_set_window_text_w as *const () as usize,
        ("user32.dll", "SetWindowTextA") => hle_set_window_text_a as *const () as usize,
        ("user32.dll", "PeekMessageW") => hle_peek_message_w as *const () as usize,
        ("user32.dll", "PeekMessageA") => hle_peek_message_a as *const () as usize,
        ("user32.dll", "GetMessageW") => hle_get_message_w as *const () as usize,
        ("user32.dll", "GetMessageA") => hle_get_message_a as *const () as usize,
        ("user32.dll", "TranslateMessage") => hle_translate_message as *const () as usize,
        ("user32.dll", "DispatchMessageW") => hle_dispatch_message_w_entry341 as *const () as usize,
        ("user32.dll", "DispatchMessageA") => hle_dispatch_message_a_entry341 as *const () as usize,
        ("user32.dll", "DefWindowProcW") => hle_def_window_proc_w as *const () as usize,
        ("user32.dll", "DefWindowProcA") => hle_def_window_proc_a as *const () as usize,
        ("user32.dll", "PostQuitMessage") => hle_post_quit_message as *const () as usize,
        ("user32.dll", "PostMessageA") => hle_post_message_a as *const () as usize,
        ("user32.dll", "PostMessageW") => hle_post_message_w as *const () as usize,
        ("user32.dll", "SendMessageW") => hle_send_message_w_entry341 as *const () as usize,
        ("user32.dll", "SendMessageA") => hle_send_message_a_entry341 as *const () as usize,
        ("user32.dll", "GetClientRect") => hle_get_client_rect as *const () as usize,
        ("user32.dll", "GetWindowRect") => hle_get_window_rect as *const () as usize,
        ("comctl32.dll", "CreateStatusWindowW") => {
            hle_create_status_window_w_entry390 as *const () as usize
        }
        ("comctl32.dll", "CreateToolbarEx") => hle_create_toolbar_ex_entry390 as *const () as usize,
        ("user32.dll", "SetWindowPlacement") => {
            hle_set_window_placement_entry390 as *const () as usize
        }
        ("user32.dll", "AdjustWindowRect") => hle_adjust_window_rect as *const () as usize,
        ("user32.dll", "AdjustWindowRectEx") => hle_adjust_window_rect_ex as *const () as usize,
        ("user32.dll", "AdjustWindowRectExForDpi") => {
            hle_adjust_window_rect_ex_for_dpi as *const () as usize
        }
        (
            "user32.dll",
            "SetWindowLongPtrW" | "SetWindowLongPtrA" | "SetWindowLongW" | "SetWindowLongA",
        ) => hle_set_window_long_ptr_w as *const () as usize,
        (
            "user32.dll",
            "GetWindowLongPtrW" | "GetWindowLongPtrA" | "GetWindowLongW" | "GetWindowLongA",
        ) => hle_get_window_long_ptr_w as *const () as usize,
        ("user32.dll", "SetWindowPos") => hle_set_window_pos as *const () as usize,
        ("user32.dll", "MoveWindow") => hle_move_window as *const () as usize,
        ("user32.dll", "GetAsyncKeyState") => hle_get_async_key_state as *const () as usize,
        ("user32.dll", "GetKeyState") => hle_get_key_state as *const () as usize,
        ("user32.dll", "GetCursorPos") => hle_get_cursor_pos as *const () as usize,
        ("user32.dll", "ScreenToClient") => hle_screen_to_client as *const () as usize,
        ("user32.dll", "SetCursor") => hle_set_cursor as *const () as usize,
        ("user32.dll", "LoadCursorW" | "LoadCursorA") => hle_load_cursor_w as *const () as usize,
        ("user32.dll", "LoadIconW") => hle_load_icon_w as *const () as usize,
        ("user32.dll", "LoadIconA") => hle_load_icon_a as *const () as usize,
        ("user32.dll", "ShowCursor") => hle_show_cursor as *const () as usize,
        ("user32.dll", "MessageBoxW") => hle_message_box_w as *const () as usize,
        ("user32.dll", "MessageBoxA") => hle_message_box_a as *const () as usize,
        ("user32.dll", "SetProcessDPIAware") => hle_set_process_dpi_aware as *const () as usize,
        ("user32.dll", "SetProcessDpiAwarenessContext") => {
            hle_set_process_dpi_awareness_context as *const () as usize
        }
        ("user32.dll", "GetDpiForWindow") => hle_get_dpi_for_window as *const () as usize,
        ("user32.dll", "GetSystemMetrics") => hle_get_system_metrics as *const () as usize,
        ("user32.dll", "EnumDisplaySettingsW") => hle_enum_display_settings_w as *const () as usize,
        ("user32.dll", "IsIconic") => hle_is_iconic as *const () as usize,
        ("user32.dll", "SystemParametersInfoW") => {
            hle_system_parameters_info_w_with_ncm as *const () as usize
        }
        ("user32.dll", "GetDC") => hle_get_dc as *const () as usize,
        ("user32.dll", "ReleaseDC") => hle_release_dc as *const () as usize,
        ("user32.dll", "BeginPaint") => hle_begin_paint as *const () as usize,
        ("user32.dll", "EndPaint") => hle_end_paint as *const () as usize,
        ("gdi32.dll", "GetStockObject") => hle_get_stock_object as *const () as usize,
        ("gdi32.dll", "CreateSolidBrush") => hle_create_solid_brush as *const () as usize,
        ("gdi32.dll", "GetDeviceCaps") => hle_get_device_caps as *const () as usize,
        ("gdi32.dll", "StretchDIBits") => hle_gdi32_stretch_dibits as *const () as usize,
        // BCrypt / Input / DX / Audio / DirectStorage
        ("bcrypt.dll", "BCryptGenRandom") => hle_bcrypt_gen_random as *const () as usize,
        ("bcryptprimitives.dll", "ProcessPrng") => hle_process_prng as *const () as usize,
        // All XInput versions use the same session-aware OS exports for static
        // imports, GetProcAddress and direct OS-extension calls.
        ("xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll", _) => {
            return al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, sym_name)
        }
        ("dxgi.dll", "CreateDXGIFactory" | "CreateDXGIFactory1") => {
            hle_create_dxgi_factory as *const () as usize
        }
        ("dxgi.dll", "CreateDXGIFactory2") => hle_create_dxgi_factory2 as *const () as usize,
        ("dxgi.dll", "DXGIDeclareAdapterRemovalSupport") => {
            hle_dxgi_declare_adapter_removal_support as *const () as usize
        }
        (
            "d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll",
            "D3D12CreateDevice" | "D3D12CreateDeviceX",
        ) => hle_d3d12_create_device as *const () as usize,
        ("d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll", "D3D12XboxCreateDevice") => {
            hle_d3d12_xbox_create_device as *const () as usize
        }
        ("d3d12.dll" | "d3d12_x.dll" | "d3d12_xs.dll", "D3D12SerializeRootSignature") => {
            hle_d3d12_serialize_root_signature as *const () as usize
        }
        (
            "d3d12.dll" | "d3d12core.dll" | "d3d12_x.dll" | "d3d12_xs.dll",
            "D3D12SerializeVersionedRootSignature",
        ) => hle_d3d12_serialize_versioned_root_signature as *const () as usize,
        (
            "d3d12.dll" | "d3d12core.dll" | "d3d12_x.dll" | "d3d12_xs.dll",
            "D3D12GetInterface"
            | "D3D12GetDebugInterface"
            | "D3D12EnableExperimentalFeatures"
            | "D3D12CreateRootSignatureDeserializer"
            | "D3D12CreateVersionedRootSignatureDeserializer"
            | "D3D12SDKVersion",
        ) => {
            return al_hle::d3d12_agility::lookup_d3d12_agility_export(sym_name);
        }
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCompile",
        ) => hle_d3d_compile_abi as *const () as usize,
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCompile2",
        ) => hle_d3d_compile2_abi as *const () as usize,
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCompileFromFile",
        ) => hle_d3d_compile_from_file_abi as *const () as usize,
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCreateBlob",
        ) => hle_d3d_create_blob_abi as *const () as usize,
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DReflect",
        ) => hle_d3d_reflect_abi as *const () as usize,
        ("d3d11.dll", "D3D11On12CreateDevice") => hle_d3d11on12_create_device as *const () as usize,
        ("d2d1.dll", "D2D1CreateFactory") => {
            let _ = hle_d2d1_create_factory;
            al_hle::d2d1_com::hle_d2d1_create_factory as *const () as usize
        }
        ("d2d1.dll", "D2D1MakeRotateMatrix") => {
            al_hle::d2d1_com::hle_d2d1_make_rotate_matrix as *const () as usize
        }
        ("d2d1.dll", "D2D1MakeSkewMatrix") => {
            al_hle::d2d1_com::hle_d2d1_make_skew_matrix as *const () as usize
        }
        ("d2d1.dll", "D2D1IsMatrixInvertible") => {
            al_hle::d2d1_com::hle_d2d1_is_matrix_invertible as *const () as usize
        }
        ("d2d1.dll", "D2D1InvertMatrix") => {
            al_hle::d2d1_com::hle_d2d1_invert_matrix as *const () as usize
        }
        ("dwrite.dll", "DWriteCreateFactory") => {
            let _ = hle_dwrite_create_factory;
            al_hle::dwrite_com::hle_dwrite_create_factory as *const () as usize
        }
        ("dcomp.dll", "DCompositionCreateDevice") => {
            let _ = hle_dcomposition_create_device;
            al_hle::dcomp_com::hle_dcomposition_create_device as *const () as usize
        }
        ("dcomp.dll", "DCompositionCreateDevice2") => {
            al_hle::dcomp_com::hle_dcomposition_create_device2 as *const () as usize
        }
        ("dcomp.dll", "DCompositionCreateDevice3") => {
            al_hle::dcomp_com::hle_dcomposition_create_device3 as *const () as usize
        }
        ("xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll", "XAudio2Create") => {
            let _ = hle_xaudio2_create;
            al_hle::xaudio2_com::hle_xaudio2_create as *const () as usize
        }
        (
            "xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll",
            "XAudio2CreateWithVersionInfo",
        ) => al_hle::xaudio2_com::hle_xaudio2_create_with_version_info as *const () as usize,
        ("xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll", "CreateAudioReverb") => {
            al_hle::xaudio2_com::hle_create_audio_reverb as *const () as usize
        }
        ("xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll", "CreateAudioVolumeMeter") => {
            al_hle::xaudio2_com::hle_create_audio_volume_meter as *const () as usize
        }
        (
            "xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll" | "x3daudio1_7.dll",
            "X3DAudioInitialize",
        ) => al_hle::xaudio2_com::hle_x3daudio_initialize as *const () as usize,
        (
            "xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll" | "x3daudio1_7.dll",
            "X3DAudioCalculate",
        ) => al_hle::xaudio2_com::hle_x3daudio_calculate as *const () as usize,
        // Entry #429: built-from-scratch dsound.dll (DirectSound 8 playback & capture COM)
        ("dsound.dll", "DirectSoundCreate" | "DirectSoundCreate8") => {
            al_hle::audio_dsound::hle_direct_sound_create as *const () as usize
        }
        ("dsound.dll", "DirectSoundCaptureCreate" | "DirectSoundCaptureCreate8") => {
            al_hle::audio_dsound::hle_direct_sound_capture_create as *const () as usize
        }
        ("dsound.dll", "DirectSoundEnumerateW") => {
            al_hle::audio_dsound::hle_direct_sound_enumerate_w as *const () as usize
        }
        ("dsound.dll", "DirectSoundEnumerateA") => {
            al_hle::audio_dsound::hle_direct_sound_enumerate_a as *const () as usize
        }
        ("dsound.dll", "DirectSoundCaptureEnumerateW") => {
            al_hle::audio_dsound::hle_direct_sound_capture_enumerate_w as *const () as usize
        }
        ("dsound.dll", "DirectSoundCaptureEnumerateA") => {
            al_hle::audio_dsound::hle_direct_sound_capture_enumerate_a as *const () as usize
        }
        ("dsound.dll", "GetDeviceID") => {
            al_hle::audio_dsound::hle_get_device_id as *const () as usize
        }
        // Entry #203: built-from-scratch oleaut32.dll (BSTR, SAFEARRAY, VARIANT, Date/Time, ErrorInfo)
        ("oleaut32.dll", "SysAllocStringByteLen") => {
            al_hle::oleaut32_com::hle_sys_alloc_string_byte_len as *const () as usize
        }
        ("oleaut32.dll", "SysReAllocString") => {
            al_hle::oleaut32_com::hle_sys_realloc_string as *const () as usize
        }
        ("oleaut32.dll", "SysReAllocStringLen") => {
            al_hle::oleaut32_com::hle_sys_realloc_string_len as *const () as usize
        }
        ("oleaut32.dll", "SysStringByteLen") => {
            al_hle::oleaut32_com::hle_sys_string_byte_len as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayCreate") => {
            al_hle::oleaut32_com::hle_safe_array_create as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayCreateEx") => {
            al_hle::oleaut32_com::hle_safe_array_create_ex as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayCopy") => {
            al_hle::oleaut32_com::hle_safe_array_copy as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayGetDim") => {
            al_hle::oleaut32_com::hle_safe_array_get_dim as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayGetElemsize") => {
            al_hle::oleaut32_com::hle_safe_array_get_elemsize as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayGetLBound") => {
            al_hle::oleaut32_com::hle_safe_array_get_lbound as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayGetUBound") => {
            al_hle::oleaut32_com::hle_safe_array_get_ubound as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayLock") => {
            al_hle::oleaut32_com::hle_safe_array_lock as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayUnlock") => {
            al_hle::oleaut32_com::hle_safe_array_unlock as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayAccessData") => {
            al_hle::oleaut32_com::hle_safe_array_access_data as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayUnaccessData") => {
            al_hle::oleaut32_com::hle_safe_array_unaccess_data as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayGetElement") => {
            al_hle::oleaut32_com::hle_safe_array_get_element as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayRedim") => {
            al_hle::oleaut32_com::hle_safe_array_redim as *const () as usize
        }
        ("oleaut32.dll", "SafeArrayGetVartype") => {
            al_hle::oleaut32_com::hle_safe_array_get_vartype as *const () as usize
        }
        ("oleaut32.dll", "VariantCopy") => {
            al_hle::oleaut32_com::hle_variant_copy as *const () as usize
        }
        ("oleaut32.dll", "VariantCopyInd") => {
            al_hle::oleaut32_com::hle_variant_copy_ind as *const () as usize
        }
        ("oleaut32.dll", "VariantChangeType") => {
            al_hle::oleaut32_com::hle_variant_change_type as *const () as usize
        }
        ("oleaut32.dll", "VariantChangeTypeEx") => {
            al_hle::oleaut32_com::hle_variant_change_type_ex as *const () as usize
        }
        ("oleaut32.dll", "VariantCompare") => {
            al_hle::oleaut32_com::hle_variant_compare as *const () as usize
        }
        ("oleaut32.dll", "SystemTimeToVariantTime") => {
            al_hle::oleaut32_com::hle_system_time_to_variant_time as *const () as usize
        }
        ("oleaut32.dll", "VariantTimeToSystemTime") => {
            al_hle::oleaut32_com::hle_variant_time_to_system_time as *const () as usize
        }
        ("oleaut32.dll", "DosDateTimeToVariantTime") => {
            al_hle::oleaut32_com::hle_dos_date_time_to_variant_time as *const () as usize
        }
        ("oleaut32.dll", "VariantTimeToDosDateTime") => {
            al_hle::oleaut32_com::hle_variant_time_to_dos_date_time as *const () as usize
        }
        ("oleaut32.dll", "CreateErrorInfo") => {
            al_hle::oleaut32_com::hle_create_error_info as *const () as usize
        }
        ("gameinput.dll", "GameInputCreate") => hle_gameinput_create as *const () as usize,
        (
            "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
            "DStorageGetFactory",
        ) => hle_dstorage_get_factory as *const () as usize,
        (
            "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
            "DStorageSetConfiguration" | "DStorageSetConfiguration1",
        ) => hle_dstorage_set_configuration as *const () as usize,
        (
            "dstorage.dll" | "dstoragecore.dll" | "dstorage_x.dll" | "dstorage_xs.dll",
            "DStorageCreateCompressionCodec",
        ) => hle_dstorage_create_compression_codec as *const () as usize,
        // Winsock2
        ("ws2_32.dll" | "wsock32.dll", "WSAStartup") => hle_ws2_startup as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "WSACleanup") => hle_ws2_cleanup as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "WSAGetLastError") => {
            hle_ws2_get_last_error as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "WSASetLastError") => {
            hle_ws2_set_last_error as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "socket") => hle_ws2_socket as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "closesocket") => hle_ws2_closesocket as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "bind") => hle_ws2_bind_entry336 as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "connect") => hle_ws2_connect_entry336 as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "listen") => hle_ws2_listen as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "accept") => hle_ws2_accept_entry336 as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "WSAAccept") => {
            hle_ws2_wsa_accept_entry539 as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "getsockname") => {
            hle_ws2_getsockname_entry336 as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "ioctlsocket") => hle_ws2_ioctlsocket as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "select") => hle_ws2_select as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "send") => hle_ws2_send as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "recv") => hle_ws2_recv as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "sendto") => hle_ws2_sendto as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "recvfrom") => hle_ws2_recvfrom as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "getpeername") => hle_ws2_getpeername as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "setsockopt") => hle_ws2_setsockopt as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "getsockopt") => hle_ws2_getsockopt as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "shutdown") => hle_ws2_shutdown as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "htonl") => hle_ws2_htonl as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "ntohl") => hle_ws2_ntohl as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "htons") => hle_ws2_htons as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "ntohs") => hle_ws2_ntohs as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "inet_addr") => hle_ws2_inet_addr as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "inet_ntoa") => hle_ws2_inet_ntoa as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "__WSAFDIsSet") => {
            hle_ws2_wsa_fd_isset as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "gethostname") => hle_ws2_gethostname as *const () as usize,
        ("ws2_32.dll" | "wsock32.dll", "gethostbyname") => {
            hle_ws2_gethostbyname as *const () as usize
        }
        ("ws2_32.dll" | "wsock32.dll", "gethostbyaddr") => {
            hle_ws2_gethostbyaddr as *const () as usize
        }
        // CRT
        ("msvcrt.dll" | "ucrtbase.dll", "exit") => hle_crt_exit as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_exit" | "_Exit") => {
            hle_crt_underscore_exit as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "abort" | "terminate") => {
            hle_crt_abort as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_wassert") => hle_crt_wassert as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_amsg_exit") => hle_crt_amsg_exit as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_onexit") => hle_crt_onexit as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "atexit" | "_crt_atexit" | "_crt_at_quick_exit") => {
            hle_crt_atexit as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_cexit" | "_c_exit") => {
            hle_crt_cexit as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_register_onexit_function") => {
            hle_crt_register_onexit as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_initialize_onexit_table") => {
            hle_crt_init_onexit_table as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_execute_onexit_table") => {
            hle_crt_execute_onexit_table as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__getmainargs") => {
            hle_crt_getmainargs as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__wgetmainargs") => {
            hle_crt_wgetmainargs as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_initterm") => hle_crt_initterm as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_initterm_e") => hle_crt_initterm_e as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll",
            "__setusermatherr"
            | "_set_app_type"
            | "__set_app_type"
            | "_set_invalid_parameter_handler"
            | "_set_new_mode",
        ) => hle_crt_noop_void as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll",
            "_configure_narrow_argv"
            | "_configure_wide_argv"
            | "_initialize_narrow_environment"
            | "_initialize_wide_environment"
            | "_seh_filter_exe",
        ) => hle_crt_ret_zero as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p___argc") => hle_crt_p_argc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p___argv") => hle_crt_p_argv as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p___wargv") => hle_crt_p_wargv as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p__commode") => hle_crt_p_commode as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p__fmode") => hle_crt_p_fmode as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p__acmdln") => hle_crt_p_acmdln as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__p__wcmdln") => hle_crt_p_wcmdln as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_get_initial_narrow_environment") => {
            hle_crt_initial_narrow_env as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_get_initial_wide_environment") => {
            hle_crt_initial_wide_env as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__acrt_iob_func") => {
            hle_crt_acrt_iob_func as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "__iob_func") => hle_crt_iob_func as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_fpreset") => hle_crt_fpreset as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_errno") => hle_crt_errno as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "__doserrno") => hle_crt_doserrno as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "signal") => hle_crt_signal as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "malloc" | "_malloc_base") => {
            hle_crt_malloc as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "calloc" | "_calloc_base") => {
            hle_crt_calloc as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "realloc") => hle_crt_realloc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "free" | "_aligned_free" | "_free_base") => {
            hle_crt_free as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_aligned_malloc") => {
            hle_crt_aligned_malloc as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_aligned_realloc") => {
            hle_crt_aligned_realloc as *const () as usize
        }
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "memcpy" | "memmove",
        ) => hle_crt_memcpy as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll", "memset") => {
            hle_crt_memset as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll", "memcmp") => {
            hle_crt_memcmp as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "strlen") => hle_crt_strlen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strnlen") => hle_crt_strnlen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strcmp") => hle_crt_strcmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strncmp") => hle_crt_strncmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_stricmp" | "stricmp") => {
            hle_crt_stricmp as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "wcslen") => hle_crt_wcslen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcscmp") => hle_crt_wcscmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strcoll") => hle_crt_strcmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcscoll") => hle_crt_wcscmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strxfrm") => hle_crt_strxfrm as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcsxfrm") => hle_crt_wcsxfrm as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "setlocale") => hle_crt_setlocale as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "iswctype") => hle_crt_iswctype as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "towlower") => hle_crt_towlower as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "towupper") => hle_crt_towupper as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strftime") => hle_crt_strftime as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcsftime") => hle_crt_wcsftime as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "rand") => hle_crt_rand as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "srand") => hle_crt_srand as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "puts") => hle_crt_puts as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "putchar") => hle_crt_putchar as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fflush" | "_flushall") => {
            hle_crt_fflush as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "ceil") => hle_crt_ceil as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ceilf") => hle_crt_ceilf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "floor") => hle_crt_floor as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "floorf") => hle_crt_floorf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "sqrt") => hle_crt_sqrt as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "sqrtf") => hle_crt_sqrtf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "sin") => hle_crt_sin as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "sinf") => hle_crt_sinf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "cos") => hle_crt_cos as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "cosf") => hle_crt_cosf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tan") => hle_crt_tan as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tanf") => hle_crt_tanf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "atan2") => hle_crt_atan2 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "atan2f") => hle_crt_atan2f as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "pow") => hle_crt_pow as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "powf") => hle_crt_powf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "exp") => hle_crt_exp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "expf") => hle_crt_expf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log") => hle_crt_log as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "logf") => hle_crt_logf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fabs") => hle_crt_fabs as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fabsf") => hle_crt_fabsf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ldexp") => hle_crt_ldexp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log10") => hle_crt_log10 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log10f") => hle_crt_log10f as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log2") => hle_crt_log2 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "log2f") => hle_crt_log2f as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tanh") => hle_crt_tanh as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tanhf") => hle_crt_tanhf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fmod") => hle_crt_fmod as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fmodf") => hle_crt_fmodf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "round") => hle_crt_round as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "roundf") => hle_crt_roundf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "trunc") => hle_crt_trunc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "truncf") => hle_crt_truncf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "exp2") => hle_crt_exp2 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "exp2f") => hle_crt_exp2f as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "cbrt") => hle_crt_cbrt as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "cbrtf") => hle_crt_cbrtf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "hypot") => hle_crt_hypot as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "hypotf") => hle_crt_hypotf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_register_thread_local_exe_atexit_callback") => {
            hle_crt_register_thread_local_exe_atexit_callback as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_set_fmode") => hle_crt_set_fmode as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_get_fmode") => hle_crt_get_fmode as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_configthreadlocale") => {
            hle_crt_configthreadlocale as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "fprintf") => al_win64_fprintf_thunk as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "printf") => al_win64_printf_thunk as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "vfprintf") => hle_crt_vfprintf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_vsnprintf" | "vsnprintf") => {
            hle_crt_vsnprintf as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "vswprintf_s" | "_vsnwprintf_s") => {
            hle_crt_vswprintf_s as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_vscprintf") => hle_crt_vscprintf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fopen") => hle_crt_fopen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wfopen") => hle_crt_wfopen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "freopen_s") => hle_crt_freopen_s as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "freopen") => hle_crt_freopen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tmpfile") => hle_crt_tmpfile as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "tmpnam") => hle_crt_tmpnam as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "rename") => hle_crt_rename as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_fdopen") => hle_crt_fdopen as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fclose") => hle_crt_fclose as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_fileno") => hle_crt_fileno as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_get_osfhandle") => {
            hle_crt_get_osfhandle as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_lseeki64") => hle_crt_lseeki64 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_filelengthi64") => {
            hle_crt_filelengthi64 as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_fstat64") => hle_crt_fstat64 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_futime64") => hle_crt_futime64 as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fread") => hle_crt_fread as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fwrite") => hle_crt_fwrite as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fputc" | "putc") => hle_crt_fputc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fputs") => hle_crt_fputs as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fgetc" | "getc") => hle_crt_fgetc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ungetc") => hle_crt_ungetc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fgetwc" | "getwc") => hle_crt_fgetwc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fputwc" | "putwc") => hle_crt_fputwc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "ungetwc") => hle_crt_ungetwc as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fgetpos") => hle_crt_fgetpos as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "fsetpos") => hle_crt_fsetpos as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "setvbuf") => hle_crt_setvbuf as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_write") => hle_crt_write as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_read") => hle_crt_read as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "___lc_codepage_func") => {
            hle_crt_lc_codepage_func as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "___mb_cur_max_func") => {
            hle_crt_mb_cur_max_func as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_ismbblead") => hle_crt_ismbblead as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "localeconv") => hle_crt_localeconv as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_strdup" | "strdup") => {
            hle_crt_strdup as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "memchr") => hle_crt_memchr as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strchr") => hle_crt_strchr as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "wcsrchr") => hle_crt_wcsrchr as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wcsnicmp" | "wcsnicmp") => {
            hle_crt_wcsnicmp as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "strtoul") => hle_crt_strtoul as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "strerror") => hle_crt_strerror as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "getenv") => hle_crt_getenv as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "getenv_s") => hle_crt_getenv_s as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_beginthread") => {
            hle_crt_beginthread as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_beginthreadex") => {
            hle_crt_beginthreadex as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_endthreadex") => {
            hle_crt_endthreadex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateEventExW") => {
            hle_create_event_ex_w as *const () as usize
        }
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "_setjmp" | "__intrinsic_setjmp" | "__intrinsic_setjmpex",
        ) => hle_crt_setjmp as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll", "longjmp") => {
            hle_crt_longjmp as *const () as usize
        }
        ("vcruntime140.dll" | "vcruntime140_1.dll", "__std_terminate") => {
            hle_crt_abort as *const () as usize
        }
        ("vcruntime140.dll" | "vcruntime140_1.dll", "__current_exception") => {
            hle_vcrt_current_exception as *const () as usize
        }
        ("vcruntime140.dll" | "vcruntime140_1.dll", "__current_exception_context") => {
            hle_vcrt_current_exception_context as *const () as usize
        }
        (
            "msvcrt.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "__CxxFrameHandler" | "__CxxFrameHandler3" | "__CxxFrameHandler4",
        ) => hle_vcrt_cxx_frame_handler as *const () as usize,
        ("msvcrt.dll" | "vcruntime140.dll" | "vcruntime140_1.dll", "_CxxThrowException") => {
            hle_vcrt_cxx_throw_exception as *const () as usize
        }
        ("vcruntime140.dll" | "vcruntime140_1.dll", "__uncaught_exceptions")
        | ("msvcp140.dll", "?uncaught_exceptions@std@@YAHXZ") => {
            hle_vcrt_uncaught_exceptions as *const () as usize
        }
        ("msvcp140.dll", "?uncaught_exception@std@@YA_NXZ") => {
            hle_msvcp_uncaught_exception as *const () as usize
        }
        ("msvcrt.dll" | "vcruntime140.dll" | "vcruntime140_1.dll", "__RTDynamicCast") => {
            hle_rt_dynamic_cast as *const () as usize
        }
        ("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z") => {
            hle_std_fiopen_a as *const () as usize
        }
        ("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z") => {
            hle_std_fiopen_w as *const () as usize
        }
        (
            "msvcp140.dll",
            "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z",
        ) => hle_msvcp_istream_read as *const () as usize,
        (
            "msvcp140.dll",
            "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z",
        ) => hle_msvcp_streambuf_xsgetn as *const () as usize,
        (
            "msvcp140.dll",
            "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
        ) => hle_msvcp_istream_tellg as *const () as usize,
        (
            "msvcp140.dll",
            "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
        ) => hle_msvcp_istream_seekg_off as *const () as usize,
        (
            "msvcp140.dll",
            "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z",
        ) => hle_msvcp_istream_seekg_fpos as *const () as usize,
        (
            "msvcp140.dll",
            "?sgetc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        ) => hle_msvcp_streambuf_sgetc as *const () as usize,
        (
            "msvcp140.dll",
            "?sbumpc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ"
            | "?uflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
        ) => hle_msvcp_streambuf_sbumpc as *const () as usize,
        (
            "msvcp140.dll",
            "?snextc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        ) => hle_msvcp_streambuf_snextc as *const () as usize,
        (
            "msvcp140.dll",
            "?peek@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        ) => hle_msvcp_istream_peek as *const () as usize,
        (
            "msvcp140.dll",
            "?_Ipfx@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_N_N@Z",
        ) => hle_msvcp_istream_ipfx as *const () as usize,
        (
            "msvcp140.dll",
            "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAI@Z",
        ) => hle_msvcp_istream_extract_u32 as *const () as usize,
        (
            "msvcp140.dll",
            "?swap@?$basic_istream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z",
        ) => hle_msvcp_istream_swap as *const () as usize,
        (
            "msvcp140.dll",
            "?pubseekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z",
        ) => hle_msvcp_streambuf_pubseekoff as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "__C_specific_handler",
        ) => hle_c_specific_handler as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "_purecall",
        ) => hle_crt_ret_zero as *const () as usize,
        (
            "msvcrt.dll" | "ucrtbase.dll" | "vcruntime140.dll" | "vcruntime140_1.dll",
            "__chkstk" | "_chkstk" | "___chkstk_ms",
        ) => chkstk_stub_addr() as usize,
        // Advapi32 / Ole32 / Combase / Shell32
        ("advapi32.dll", "RegOpenKeyExW" | "RegOpenKeyExA") => {
            if let Some(addr) =
                al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, sym_name)
            {
                return Some(addr);
            }
            hle_advapi_reg_open_not_found as *const () as usize
        }
        ("advapi32.dll", "RegQueryValueExW" | "RegQueryValueExA") => {
            if let Some(addr) =
                al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, sym_name)
            {
                return Some(addr);
            }
            hle_advapi_reg_query_not_found as *const () as usize
        }
        ("advapi32.dll", "RegCloseKey") => {
            if let Some(addr) =
                al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, sym_name)
            {
                return Some(addr);
            }
            hle_advapi_reg_close as *const () as usize
        }
        ("advapi32.dll", "AllocateLocallyUniqueId") => {
            hle_advapi_allocate_luid as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoInitializeEx") => hle_ole_co_init_ex as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoInitialize") => hle_ole_co_init as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoUninitialize") => hle_ole_co_uninit as *const () as usize,
        ("ole32.dll" | "combase.dll", "CoTaskMemAlloc") => {
            hle_ole_co_task_mem_alloc as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoTaskMemRealloc") => {
            hle_ole_co_task_mem_realloc as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoTaskMemFree") => {
            hle_ole_co_task_mem_free as *const () as usize
        }
        ("ole32.dll" | "combase.dll", "CoCreateInstance") => {
            let _ = hle_ole_co_create_instance;
            al_hle::win64_os_ext::ole32::hle_co_create_instance as *const () as usize
        }
        ("shell32.dll", "CommandLineToArgvW") => {
            hle_shell_command_line_to_argv_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "VirtualQueryEx") => {
            hle_virtual_query_ex as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ExpandEnvironmentStringsW") => {
            hle_expand_environment_strings_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "ReOpenFile") => hle_reopen_file as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "DisconnectNamedPipe") => {
            hle_disconnect_named_pipe_entry346 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetCompressedFileSizeW") => {
            hle_get_compressed_file_size_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstFileExA") => {
            hle_find_first_file_ex_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateNamedPipeA") => {
            hle_create_named_pipe_a_entry346 as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "OpenSemaphoreA") => {
            hle_open_semaphore_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetNamedPipeServerProcessId") => {
            hle_get_named_pipe_server_process_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetNamedPipeClientProcessId") => {
            hle_get_named_pipe_client_process_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetNamedPipeHandleStateA") => {
            hle_get_named_pipe_handle_state_a as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CancelSynchronousIo") => {
            hle_cancel_synchronous_io as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "QueueUserWorkItem") => {
            hle_queue_user_work_item as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateThreadpoolWork") => {
            hle_create_threadpool_work as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SubmitThreadpoolWork") => {
            hle_submit_threadpool_work as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CloseThreadpoolWork") => {
            hle_close_threadpool_work as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "TrySubmitThreadpoolCallback") => {
            hle_try_submit_threadpool_callback_with_teb as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FreeLibraryWhenCallbackReturns") => {
            hle_free_library_when_callback_returns as *const () as usize
        }
        ("msvcrt.dll" | "ucrtbase.dll", "_msize") => hle_crt_msize as *const () as usize,
        _ => {
            if matches!(canonical_dll, "ucrtbase.dll" | "msvcrt.dll") {
                if let Some(base) = sym_name.strip_prefix("_o_") {
                    if !base.is_empty() && !base.starts_with("_o_") {
                        return hle_target_addr_for_symbol(canonical_dll, base);
                    }
                }
            }
            return al_hle::win64_os_ext::lookup_win64_os_export(canonical_dll, sym_name);
        }
    };
    Some(addr as u64)
}

unsafe extern "win64" fn hle_system_parameters_info_w_with_ncm(
    ui_action: u32,
    ui_param: u32,
    pv_param: *mut c_void,
    f_win_ini: u32,
) -> i32 {
    const SPI_GETNONCLIENTMETRICS: u32 = 0x0029;
    const NCM_MIN_BYTES: usize = 500;
    if ui_action == SPI_GETNONCLIENTMETRICS && !pv_param.is_null() && (pv_param as usize) >= 0x10000
    {
        let sz = ui_param as usize;
        if sz >= NCM_MIN_BYTES || sz == 0 {
            let write_len = if sz == 0 { NCM_MIN_BYTES } else { sz.min(504) };
            let out = std::slice::from_raw_parts_mut(pv_param.cast::<u8>(), write_len);
            out.fill(0);
            let cb_size = (write_len as u32).to_le_bytes();
            out[0..4].copy_from_slice(&cb_size);
            // Default border/scroll/caption metrics matching Windows 10 defaults.
            out[4..8].copy_from_slice(&1i32.to_le_bytes()); // iBorderWidth
            out[8..12].copy_from_slice(&17i32.to_le_bytes()); // iScrollWidth
            out[12..16].copy_from_slice(&17i32.to_le_bytes()); // iScrollHeight
            out[16..20].copy_from_slice(&36i32.to_le_bytes()); // iCaptionWidth
            out[20..24].copy_from_slice(&22i32.to_le_bytes()); // iCaptionHeight
            out[116..120].copy_from_slice(&22i32.to_le_bytes()); // iSmCaptionWidth
            out[120..124].copy_from_slice(&22i32.to_le_bytes()); // iSmCaptionHeight
            out[216..220].copy_from_slice(&19i32.to_le_bytes()); // iMenuWidth
            out[220..224].copy_from_slice(&19i32.to_le_bytes()); // iMenuHeight
            let face_u16: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
            for lf_off in [24usize, 124, 224, 316, 408] {
                if lf_off + 92 <= write_len {
                    out[lf_off..lf_off + 4].copy_from_slice(&(-12i32).to_le_bytes()); // lfHeight
                    out[lf_off + 16..lf_off + 20].copy_from_slice(&400i32.to_le_bytes()); // lfWeight
                    let fn_off = lf_off + 28;
                    for (i, ch) in face_u16.iter().enumerate() {
                        let b = ch.to_le_bytes();
                        out[fn_off + i * 2..fn_off + i * 2 + 2].copy_from_slice(&b);
                    }
                }
            }
            if write_len >= 504 {
                out[500..504].copy_from_slice(&4i32.to_le_bytes()); // iPaddedBorderWidth
            }
            set_last_error(0);
            return 1;
        }
    }
    hle_system_parameters_info_w(ui_action, ui_param, pv_param, f_win_ini)
}

unsafe extern "win64" fn hle_try_submit_threadpool_callback_with_teb(
    pfns: usize,
    pv: usize,
    _pcbe: usize,
) -> i32 {
    if pfns < 0x10000 {
        GuestTeb::set_current_last_error(87); // ERROR_INVALID_PARAMETER
        return 0;
    }
    type TpSimpleCb = unsafe extern "win64" fn(*mut c_void, *mut c_void);
    let env_opt = LinuxExecEnv::get_env();
    let spawned = std::thread::Builder::new()
        .name("al-tp-simple".into())
        .spawn(move || unsafe {
            let _teb = if let Some(ref env) = env_opt {
                GuestTeb::install_with_context(
                    Some(Arc::clone(&env.peb)),
                    env.tls_template.as_ref(),
                )
                .ok()
            } else {
                None
            };
            if _teb.is_some() {
                ensure_current_teb_deallocation_stack();
            }
            let _guest_thread = env_opt
                .as_ref()
                .map(|env| GuestThreadGuard::enter(&env.input_runtime, false));
            if let Some(ref env) = env_opt {
                if env.guest_exited.load(Ordering::Acquire) {
                    return;
                }
                let dll_tls: Vec<(GuestStaticTlsTemplate, Vec<u64>, u64)> = env
                    .dll_tls_templates
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                for (tmpl, _, _) in &dll_tls {
                    install_dll_tls_slot_for_current_thread(tmpl);
                }
            }
            let cb: TpSimpleCb = std::mem::transmute(pfns);
            cb(ptr::null_mut(), pv as *mut c_void);
            // Run FLS/TLS destructors while this thread's own GuestTeb/gs_base is still active!
            // Otherwise pthread-inherited gs_base causes ThreadExitRegistry::drop to corrupt the
            // spawning thread's static TLS block after `_teb` restores `previous_gs`.
            if let Some(ref env) = env_opt {
                env.threading.notify_current_thread_exit();
            }
        });
    if spawned.is_ok() {
        1
    } else {
        GuestTeb::set_current_last_error(50); // ERROR_NOT_SUPPORTED
        0
    }
}

pub(super) const PRE_EMIT_HLE_CATALOG: &[(&str, &str)] = &[
    ("kernel32.dll", "GetModuleHandleA"),
    ("kernel32.dll", "GetModuleHandleW"),
    ("kernel32.dll", "GetModuleHandleExA"),
    ("kernel32.dll", "GetModuleHandleExW"),
    ("kernel32.dll", "GetModuleFileNameA"),
    ("kernel32.dll", "GetModuleFileNameW"),
    ("kernel32.dll", "LoadLibraryA"),
    ("kernel32.dll", "LoadLibraryW"),
    ("kernel32.dll", "LoadLibraryExA"),
    ("kernel32.dll", "LoadLibraryExW"),
    ("kernel32.dll", "FreeLibrary"),
    ("kernel32.dll", "GetProcAddress"),
    ("kernel32.dll", "GetCommandLineA"),
    ("kernel32.dll", "GetCommandLineW"),
    ("kernel32.dll", "GetCurrentThreadId"),
    ("kernel32.dll", "CreateThread"),
    ("kernel32.dll", "ExitThread"),
    ("kernel32.dll", "ExitProcess"),
    ("kernel32.dll", "TerminateProcess"),
    ("kernel32.dll", "GetProcessHeap"),
    ("kernel32.dll", "HeapAlloc"),
    ("kernel32.dll", "HeapReAlloc"),
    ("kernel32.dll", "HeapFree"),
    ("kernel32.dll", "HeapSize"),
    ("kernel32.dll", "VirtualAlloc"),
    ("kernel32.dll", "VirtualAlloc2"),
    ("kernel32.dll", "VirtualFree"),
    ("kernel32.dll", "VirtualProtect"),
    ("kernel32.dll", "VirtualQuery"),
    ("kernel32.dll", "QueryPerformanceCounter"),
    ("kernel32.dll", "QueryPerformanceFrequency"),
    ("kernel32.dll", "GetTickCount64"),
    ("kernel32.dll", "Sleep"),
    ("kernel32.dll", "CreateIoCompletionPort"),
    ("kernel32.dll", "PostQueuedCompletionStatus"),
    ("kernel32.dll", "GetQueuedCompletionStatus"),
    ("kernel32.dll", "GetQueuedCompletionStatusEx"),
    ("kernel32.dll", "InitOnceExecuteOnce"),
    ("kernel32.dll", "InitOnceBeginInitialize"),
    ("kernel32.dll", "InitOnceComplete"),
    ("kernel32.dll", "AcquireSRWLockExclusive"),
    ("kernel32.dll", "ReleaseSRWLockExclusive"),
    ("kernel32.dll", "SleepConditionVariableSRW"),
    ("kernel32.dll", "WakeAllConditionVariable"),
    ("kernel32.dll", "WaitOnAddress"),
    ("kernel32.dll", "WakeByAddressSingle"),
    ("kernel32.dll", "WakeByAddressAll"),
    ("kernel32.dll", "QueryThreadCycleTime"),
    ("kernel32.dll", "GetSystemTimePreciseAsFileTime"),
    ("kernel32.dll", "GetSystemTimeAdjustment"),
    ("kernel32.dll", "SetSystemTime"),
    ("kernel32.dll", "DuplicateHandle"),
    ("kernel32.dll", "OutputDebugStringA"),
    ("kernel32.dll", "OutputDebugStringW"),
    ("kernel32.dll", "RtlLookupFunctionEntry"),
    ("kernel32.dll", "RtlCaptureContext"),
    ("kernel32.dll", "RtlUnwind"),
    ("kernel32.dll", "RtlUnwindEx"),
    ("kernel32.dll", "__C_specific_handler"),
    ("kernelbase.dll", "RtlCaptureContext"),
    ("kernelbase.dll", "RtlUnwind"),
    ("kernelbase.dll", "RtlUnwindEx"),
    ("kernelbase.dll", "__C_specific_handler"),
    ("user32.dll", "RegisterClassExW"),
    ("user32.dll", "CreateWindowExW"),
    ("user32.dll", "ShowWindow"),
    ("user32.dll", "PeekMessageW"),
    ("user32.dll", "DispatchMessageW"),
    ("user32.dll", "GetClientRect"),
    ("user32.dll", "GetWindowLongPtrW"),
    ("user32.dll", "SetWindowLongPtrW"),
    ("user32.dll", "GetAsyncKeyState"),
    ("user32.dll", "EnumDisplaySettingsW"),
    ("kernel32.dll", "CreateFile2"),
    ("kernel32.dll", "GetStartupInfoA"),
    ("ntdll.dll", "RtlLookupFunctionEntry"),
    ("ntdll.dll", "RtlCaptureContext"),
    ("ntdll.dll", "RtlUnwind"),
    ("ntdll.dll", "RtlUnwindEx"),
    ("ntdll.dll", "__C_specific_handler"),
    ("bcrypt.dll", "BCryptGenRandom"),
    ("bcrypt.dll", "BCryptOpenAlgorithmProvider"),
    ("bcrypt.dll", "BCryptCloseAlgorithmProvider"),
    ("bcrypt.dll", "BCryptGetProperty"),
    ("bcrypt.dll", "BCryptSetProperty"),
    ("bcrypt.dll", "BCryptCreateHash"),
    ("bcrypt.dll", "BCryptHashData"),
    ("bcrypt.dll", "BCryptFinishHash"),
    ("bcrypt.dll", "BCryptDestroyHash"),
    ("bcrypt.dll", "BCryptDuplicateHash"),
    ("bcrypt.dll", "BCryptHash"),
    ("bcrypt.dll", "BCryptGenerateSymmetricKey"),
    ("bcrypt.dll", "BCryptDestroyKey"),
    ("bcrypt.dll", "BCryptExportKey"),
    ("bcrypt.dll", "BCryptImportKey"),
    ("bcrypt.dll", "BCryptEncrypt"),
    ("bcrypt.dll", "BCryptDecrypt"),
    ("bcrypt.dll", "BCryptDeriveKeyPBKDF2"),
    ("bcrypt.dll", "BCryptGenerateKeyPair"),
    ("bcrypt.dll", "BCryptFinalizeKeyPair"),
    ("bcrypt.dll", "BCryptImportKeyPair"),
    ("bcrypt.dll", "BCryptSignHash"),
    ("bcrypt.dll", "BCryptVerifySignature"),
    ("bcrypt.dll", "BCryptSecretAgreement"),
    ("bcrypt.dll", "BCryptDeriveKey"),
    ("bcrypt.dll", "BCryptDestroySecret"),
    ("bcrypt.dll", "BCryptKeyDerivation"),
    ("bcrypt.dll", "BCryptDeriveKeyCapi"),
    ("bcryptprimitives.dll", "ProcessPrng"),
    ("xinput1_4.dll", "XInputGetState"),
    ("xinput1_4.dll", "XInputSetState"),
    ("xinput1_4.dll", "XInputGetCapabilities"),
    ("xinput1_4.dll", "XInputEnable"),
    ("xinput1_4.dll", "XInputGetBatteryInformation"),
    ("xinput1_4.dll", "XInputGetKeystroke"),
    ("xinput1_4.dll", "XInputGetAudioDeviceIds"),
    ("xinput1_3.dll", "XInputGetState"),
    ("xinput1_3.dll", "XInputSetState"),
    ("xinput1_3.dll", "XInputGetCapabilities"),
    ("xinput1_3.dll", "XInputEnable"),
    ("xinput1_3.dll", "XInputGetBatteryInformation"),
    ("xinput1_3.dll", "XInputGetKeystroke"),
    ("xinput1_3.dll", "XInputGetAudioDeviceIds"),
    ("xinput9_1_0.dll", "XInputGetState"),
    ("xinput9_1_0.dll", "XInputSetState"),
    ("xinput9_1_0.dll", "XInputGetCapabilities"),
    ("xinput9_1_0.dll", "XInputEnable"),
    ("xinput9_1_0.dll", "XInputGetBatteryInformation"),
    ("xinput9_1_0.dll", "XInputGetKeystroke"),
    ("xinput9_1_0.dll", "XInputGetAudioDeviceIds"),
    ("version.dll", "GetFileVersionInfoSizeW"),
    ("version.dll", "GetFileVersionInfoW"),
    ("version.dll", "GetFileVersionInfoSizeExW"),
    ("version.dll", "GetFileVersionInfoExW"),
    ("version.dll", "VerQueryValueW"),
    ("msvcrt.dll", "setlocale"),
    ("msvcrt.dll", "iswctype"),
    ("msvcrt.dll", "towlower"),
    ("msvcrt.dll", "towupper"),
    ("msvcrt.dll", "strcoll"),
    ("msvcrt.dll", "wcscoll"),
    ("msvcrt.dll", "strxfrm"),
    ("msvcrt.dll", "wcsxfrm"),
    ("msvcrt.dll", "strftime"),
    ("msvcrt.dll", "wcsftime"),
    ("dxgi.dll", "CreateDXGIFactory"),
    ("dxgi.dll", "CreateDXGIFactory1"),
    ("dxgi.dll", "CreateDXGIFactory2"),
    ("dxgi.dll", "DXGIDeclareAdapterRemovalSupport"),
    ("msvcrt.dll", "_wassert"),
    ("msvcrt.dll", "vswprintf_s"),
    ("d3d12.dll", "D3D12CreateDevice"),
    ("d3d12.dll", "D3D12GetInterface"),
    ("d3d12.dll", "D3D12GetDebugInterface"),
    ("d3d12.dll", "D3D12SerializeRootSignature"),
    ("d3d12.dll", "D3D12SerializeVersionedRootSignature"),
    ("d3d12.dll", "D3D12CreateRootSignatureDeserializer"),
    ("d3d12.dll", "D3D12CreateVersionedRootSignatureDeserializer"),
    ("d3d12.dll", "D3D12EnableExperimentalFeatures"),
    ("d3d12_x.dll", "D3D12XboxCreateDevice"),
    ("d3dcompiler_47.dll", "D3DCompile"),
    ("d3dcompiler_47.dll", "D3DCompile2"),
    ("d3dcompiler_47.dll", "D3DCompileFromFile"),
    ("d3dcompiler_47.dll", "D3DCreateBlob"),
    ("d3dcompiler_47.dll", "D3DGetBlobPart"),
    ("d3dcompiler_47.dll", "D3DGetInputSignatureBlob"),
    ("d3dcompiler_47.dll", "D3DGetOutputSignatureBlob"),
    ("d3dcompiler_47.dll", "D3DGetInputAndOutputSignatureBlob"),
    ("d3dcompiler_47.dll", "D3DStripShader"),
    ("d3dcompiler_47.dll", "D3DReflect"),
    ("d3dcompiler_46.dll", "D3DCompile"),
    ("d3dcompiler_46.dll", "D3DCompile2"),
    ("d3dcompiler_46.dll", "D3DCompileFromFile"),
    ("d3dcompiler_46.dll", "D3DCreateBlob"),
    ("d3dcompiler_46.dll", "D3DGetBlobPart"),
    ("d3dcompiler_46.dll", "D3DGetInputSignatureBlob"),
    ("d3dcompiler_46.dll", "D3DGetOutputSignatureBlob"),
    ("d3dcompiler_46.dll", "D3DGetInputAndOutputSignatureBlob"),
    ("d3dcompiler_46.dll", "D3DStripShader"),
    ("d3dcompiler_46.dll", "D3DReflect"),
    ("d3dcompiler_43.dll", "D3DCompile"),
    ("d3dcompiler_43.dll", "D3DCompile2"),
    ("d3dcompiler_43.dll", "D3DCompileFromFile"),
    ("d3dcompiler_43.dll", "D3DCreateBlob"),
    ("d3dcompiler_43.dll", "D3DGetBlobPart"),
    ("d3dcompiler_43.dll", "D3DGetInputSignatureBlob"),
    ("d3dcompiler_43.dll", "D3DGetOutputSignatureBlob"),
    ("d3dcompiler_43.dll", "D3DGetInputAndOutputSignatureBlob"),
    ("d3dcompiler_43.dll", "D3DStripShader"),
    ("d3dcompiler_43.dll", "D3DReflect"),
    ("d3d11.dll", "D3D11On12CreateDevice"),
    ("d2d1.dll", "D2D1CreateFactory"),
    ("d2d1.dll", "D2D1MakeRotateMatrix"),
    ("d2d1.dll", "D2D1MakeSkewMatrix"),
    ("d2d1.dll", "D2D1IsMatrixInvertible"),
    ("d2d1.dll", "D2D1InvertMatrix"),
    ("dwrite.dll", "DWriteCreateFactory"),
    ("dcomp.dll", "DCompositionCreateDevice"),
    ("dcomp.dll", "DCompositionCreateDevice2"),
    ("dcomp.dll", "DCompositionCreateDevice3"),
    ("dstorage.dll", "DStorageGetFactory"),
    ("xaudio2_9.dll", "XAudio2Create"),
    ("xaudio2_9.dll", "XAudio2CreateWithVersionInfo"),
    ("xaudio2_9.dll", "CreateAudioReverb"),
    ("xaudio2_9.dll", "CreateAudioVolumeMeter"),
    ("xaudio2_9.dll", "X3DAudioInitialize"),
    ("xaudio2_9.dll", "X3DAudioCalculate"),
    ("xaudio2_8.dll", "XAudio2Create"),
    ("xaudio2_8.dll", "XAudio2CreateWithVersionInfo"),
    ("xaudio2_8.dll", "CreateAudioReverb"),
    ("xaudio2_8.dll", "CreateAudioVolumeMeter"),
    ("xaudio2_8.dll", "X3DAudioInitialize"),
    ("xaudio2_8.dll", "X3DAudioCalculate"),
    ("xaudio2_9redist.dll", "XAudio2Create"),
    ("xaudio2_9redist.dll", "XAudio2CreateWithVersionInfo"),
    ("xaudio2_9redist.dll", "CreateAudioReverb"),
    ("xaudio2_9redist.dll", "CreateAudioVolumeMeter"),
    ("xaudio2_9redist.dll", "X3DAudioInitialize"),
    ("xaudio2_9redist.dll", "X3DAudioCalculate"),
    ("x3daudio1_7.dll", "X3DAudioInitialize"),
    ("x3daudio1_7.dll", "X3DAudioCalculate"),
    ("dsound.dll", "DirectSoundCreate"),
    ("dsound.dll", "DirectSoundCreate8"),
    ("dsound.dll", "DirectSoundCaptureCreate"),
    ("dsound.dll", "DirectSoundCaptureCreate8"),
    ("dsound.dll", "DirectSoundEnumerateW"),
    ("dsound.dll", "DirectSoundEnumerateA"),
    ("dsound.dll", "DirectSoundCaptureEnumerateW"),
    ("dsound.dll", "DirectSoundCaptureEnumerateA"),
    ("dsound.dll", "GetDeviceID"),
    ("gameinput.dll", "GameInputCreate"),
    ("kernel32.dll", "InitializeSListHead"),
    ("kernel32.dll", "InterlockedPushEntrySList"),
    ("kernel32.dll", "InterlockedPopEntrySList"),
    ("kernel32.dll", "InterlockedFlushSList"),
    ("kernel32.dll", "QueryDepthSList"),
    ("kernel32.dll", "lstrlenW"),
    ("kernel32.dll", "lstrlenA"),
    ("kernel32.dll", "CreateMutexA"),
    ("kernel32.dll", "CreateMutexW"),
    ("kernel32.dll", "OpenMutexA"),
    ("kernel32.dll", "OpenMutexW"),
    ("kernel32.dll", "ReleaseMutex"),
    ("ws2_32.dll", "WSAStartup"),
    ("ws2_32.dll", "WSACleanup"),
    ("ws2_32.dll", "WSAGetLastError"),
    ("ws2_32.dll", "WSASetLastError"),
    ("ws2_32.dll", "socket"),
    ("ws2_32.dll", "closesocket"),
    ("ws2_32.dll", "bind"),
    ("ws2_32.dll", "connect"),
    ("ws2_32.dll", "listen"),
    ("ws2_32.dll", "accept"),
    ("ws2_32.dll", "WSAAccept"),
    ("ws2_32.dll", "getpeername"),
    ("ws2_32.dll", "getsockname"),
    ("ws2_32.dll", "getsockopt"),
    ("ws2_32.dll", "setsockopt"),
    ("ws2_32.dll", "ioctlsocket"),
    ("ws2_32.dll", "select"),
    ("ws2_32.dll", "send"),
    ("ws2_32.dll", "recv"),
    ("ws2_32.dll", "sendto"),
    ("ws2_32.dll", "recvfrom"),
    ("ws2_32.dll", "shutdown"),
    ("ws2_32.dll", "htonl"),
    ("ws2_32.dll", "htons"),
    ("ws2_32.dll", "ntohl"),
    ("ws2_32.dll", "ntohs"),
    ("ws2_32.dll", "inet_addr"),
    ("ws2_32.dll", "inet_ntoa"),
    ("ws2_32.dll", "__WSAFDIsSet"),
    ("ws2_32.dll", "gethostname"),
    ("ws2_32.dll", "gethostbyname"),
    ("ws2_32.dll", "gethostbyaddr"),
    ("vcruntime140.dll", "__current_exception"),
    ("vcruntime140.dll", "__current_exception_context"),
    ("vcruntime140.dll", "__C_specific_handler"),
    ("vcruntime140.dll", "__CxxFrameHandler3"),
    ("vcruntime140.dll", "__CxxFrameHandler4"),
    ("vcruntime140.dll", "_CxxThrowException"),
    ("msvcrt.dll", "__C_specific_handler"),
    ("kernel32.dll", "FlushViewOfFile"),
    ("kernel32.dll", "AllocConsole"),
    ("kernel32.dll", "FreeConsole"),
    ("user32.dll", "MessageBoxW"),
    ("user32.dll", "MessageBoxA"),
    ("advapi32.dll", "AllocateLocallyUniqueId"),
    ("comdlg32.dll", "GetOpenFileNameA"),
    ("comdlg32.dll", "GetSaveFileNameA"),
    ("uiautomationcore.dll", "UiaHostProviderFromHwnd"),
    ("uiautomationcore.dll", "UiaLookupId"),
    ("uiautomationcore.dll", "UiaRaiseAutomationEvent"),
    (
        "uiautomationcore.dll",
        "UiaRaiseAutomationPropertyChangedEvent",
    ),
    ("uiautomationcore.dll", "UiaReturnRawElementProvider"),
    ("uiautomationcore.dll", "UiaGetReservedMixedAttributeValue"),
    ("uiautomationcore.dll", "UiaGetReservedNotSupportedValue"),
    ("user32.dll", "MonitorFromWindow"),
    ("user32.dll", "GetMonitorInfoW"),
    ("user32.dll", "GetMonitorInfoA"),
    ("user32.dll", "EnumDisplayMonitors"),
    ("user32.dll", "GetForegroundWindow"),
    ("user32.dll", "MsgWaitForMultipleObjects"),
    ("user32.dll", "SetTimer"),
    ("user32.dll", "KillTimer"),
    ("user32.dll", "RegisterRawInputDevices"),
    ("user32.dll", "GetRawInputData"),
    ("user32.dll", "ClientToScreen"),
    ("user32.dll", "GetWindow"),
    ("user32.dll", "SetCapture"),
    ("user32.dll", "ReleaseCapture"),
    ("user32.dll", "SetCursorPos"),
    ("user32.dll", "WaitForInputIdle"),
    ("user32.dll", "FillRect"),
    ("shcore.dll", "GetDpiForMonitor"),
    ("shcore.dll", "GetProcessDpiAwareness"),
    ("shcore.dll", "SetProcessDpiAwareness"),
    ("dwmapi.dll", "DwmGetWindowAttribute"),
    ("dwmapi.dll", "DwmSetWindowAttribute"),
    ("dwmapi.dll", "DwmIsCompositionEnabled"),
    ("dwmapi.dll", "DwmExtendFrameIntoClientArea"),
    ("dwmapi.dll", "DwmFlush"),
    ("dwmapi.dll", "DwmGetColorizationColor"),
    ("kernel32.dll", "CreateEventExA"),
    ("kernel32.dll", "VerifyVersionInfoW"),
    ("kernel32.dll", "VerSetConditionMask"),
    ("kernel32.dll", "GetEnvironmentStringsW"),
    ("kernel32.dll", "FreeEnvironmentStringsW"),
    ("kernel32.dll", "GetTimeZoneInformation"),
    ("kernel32.dll", "GetDynamicTimeZoneInformation"),
    ("kernel32.dll", "GlobalMemoryStatusEx"),
    ("kernel32.dll", "GetSystemDirectoryA"),
    ("kernel32.dll", "GetSystemDirectoryW"),
    ("kernel32.dll", "GetThreadGroupAffinity"),
    ("kernel32.dll", "VirtualUnlock"),
    ("oleaut32.dll", "SysAllocString"),
    ("oleaut32.dll", "SysFreeString"),
    ("oleaut32.dll", "SysStringLen"),
    ("oleaut32.dll", "VariantInit"),
    ("oleaut32.dll", "VariantClear"),
    ("winmm.dll", "timeGetTime"),
    ("winmm.dll", "timeBeginPeriod"),
    ("winmm.dll", "timeEndPeriod"),
    ("winmm.dll", "timeGetDevCaps"),
    ("winmm.dll", "midiInGetNumDevs"),
    ("winmm.dll", "midiInGetDevCapsA"),
    ("winmm.dll", "midiInGetErrorTextA"),
    ("winmm.dll", "midiInOpen"),
    ("winmm.dll", "midiInClose"),
    ("winmm.dll", "midiInStart"),
    ("winmm.dll", "midiInStop"),
    ("winmm.dll", "joyGetNumDevs"),
    ("winmm.dll", "joyGetPos"),
    ("winmm.dll", "joyGetPosEx"),
    ("winmm.dll", "joyGetDevCapsA"),
    ("dbghelp.dll", "ImageDirectoryEntryToData"),
    ("dbghelp.dll", "ImageDirectoryEntryToDataEx"),
    ("dbghelp.dll", "ImageRvaToVa"),
    ("dbghelp.dll", "SymInitialize"),
    ("dbghelp.dll", "SymCleanup"),
    ("dbghelp.dll", "SymGetOptions"),
    ("dbghelp.dll", "SymSetOptions"),
    ("dbghelp.dll", "SymLoadModule64"),
    ("dbghelp.dll", "SymGetModuleInfo64"),
    ("dbghelp.dll", "SymFromAddr"),
    ("dbghelp.dll", "SymGetLineFromAddr64"),
    ("dbghelp.dll", "StackWalk64"),
    ("dbghelp.dll", "MiniDumpWriteDump"),
    ("imm32.dll", "ImmGetContext"),
    ("imm32.dll", "ImmReleaseContext"),
    ("imm32.dll", "ImmAssociateContext"),
    ("imm32.dll", "ImmGetCompositionStringW"),
    ("imm32.dll", "ImmSetCompositionWindow"),
    ("imm32.dll", "ImmSetCandidateWindow"),
    ("imm32.dll", "ImmSetCompositionFontA"),
    ("imm32.dll", "ImmSetCompositionFontW"),
    ("imm32.dll", "ImmNotifyIME"),
    ("crypt32.dll", "CertOpenSystemStoreA"),
    ("crypt32.dll", "CertOpenSystemStoreW"),
    ("crypt32.dll", "CertEnumCertificatesInStore"),
    ("crypt32.dll", "CertGetCertificateContextProperty"),
    ("crypt32.dll", "CertCloseStore"),
    ("crypt32.dll", "CertFreeCertificateContext"),
    ("crypt32.dll", "CryptProtectData"),
    ("crypt32.dll", "CryptUnprotectData"),
    ("crypt32.dll", "CryptHashPublicKeyInfo"),
    ("crypt32.dll", "CryptBinaryToStringA"),
    ("crypt32.dll", "CryptStringToBinaryA"),
    ("crypt32.dll", "CryptStringToBinaryW"),
    ("crypt32.dll", "CryptBinaryToStringW"),
    ("crypt32.dll", "CertGetCertificateChain"),
    ("crypt32.dll", "CertFreeCertificateChain"),
    ("crypt32.dll", "CertVerifyCertificateChainPolicy"),
    ("crypt32.dll", "CertGetNameStringA"),
    ("crypt32.dll", "CertGetNameStringW"),
    ("crypt32.dll", "CertFindCertificateInStore"),
    ("crypt32.dll", "CertDuplicateCertificateContext"),
    ("crypt32.dll", "CertCreateCertificateContext"),
    ("hid.dll", "HidD_GetHidGuid"),
    ("hid.dll", "HidD_GetAttributes"),
    ("hid.dll", "HidD_GetPreparsedData"),
    ("hid.dll", "HidD_FreePreparsedData"),
    ("hid.dll", "HidD_GetProductString"),
    ("hid.dll", "HidD_GetManufacturerString"),
    ("hid.dll", "HidD_GetSerialNumberString"),
    ("hid.dll", "HidD_GetIndexedString"),
    ("hid.dll", "HidD_GetFeature"),
    ("hid.dll", "HidD_SetFeature"),
    ("hid.dll", "HidD_GetInputReport"),
    ("hid.dll", "HidD_SetOutputReport"),
    ("hid.dll", "HidD_SetNumInputBuffers"),
    ("hid.dll", "HidP_GetCaps"),
    ("hid.dll", "HidP_GetButtonCaps"),
    ("hid.dll", "HidP_GetValueCaps"),
    ("hid.dll", "HidP_MaxDataListLength"),
    ("hid.dll", "HidP_GetData"),
    ("avrt.dll", "AvSetMmThreadCharacteristicsW"),
    ("avrt.dll", "AvSetMmThreadCharacteristicsA"),
    ("avrt.dll", "AvSetMmThreadPriority"),
    ("avrt.dll", "AvRevertMmThreadCharacteristics"),
    ("iphlpapi.dll", "GetAdaptersAddresses"),
    ("iphlpapi.dll", "GetAdaptersInfo"),
    ("iphlpapi.dll", "GetBestInterfaceEx"),
    ("iphlpapi.dll", "GetBestInterface"),
    ("uxtheme.dll", "SetWindowTheme"),
    ("uxtheme.dll", "EnableThemeDialogTexture"),
    ("uxtheme.dll", "ShouldAppsUseDarkMode"),
    ("uxtheme.dll", "AllowDarkModeForWindow"),
    ("uxtheme.dll", "OpenThemeData"),
    ("uxtheme.dll", "OpenThemeDataForDpi"),
    ("uxtheme.dll", "CloseThemeData"),
    ("uxtheme.dll", "SetPreferredAppMode"),
    ("uxtheme.dll", "RefreshImmersiveColorPolicyState"),
    ("uxtheme.dll", "FlushMenuThemes"),
    ("uxtheme.dll", "IsThemeActive"),
    ("uxtheme.dll", "IsAppThemed"),
    ("uxtheme.dll", "GetThemePartSize"),
    ("uxtheme.dll", "GetThemeColor"),
    ("uxtheme.dll", "GetThemeSysColor"),
    ("uxtheme.dll", "GetThemeInt"),
    ("uxtheme.dll", "GetThemeMargins"),
    ("shell32.dll", "SHGetFolderPathA"),
    ("shell32.dll", "SHGetSpecialFolderPathA"),
    ("shell32.dll", "SHGetSpecialFolderPathW"),
    ("shell32.dll", "DragQueryFileA"),
    ("shell32.dll", "ExtractIconExW"),
    ("shell32.dll", "SHGetFileInfoW"),
    ("shell32.dll", "ShellExecuteExW"),
    ("shlwapi.dll", "PathCanonicalizeA"),
    ("shlwapi.dll", "PathCanonicalizeW"),
    ("shlwapi.dll", "PathCombineA"),
    ("shlwapi.dll", "PathCombineW"),
    ("shlwapi.dll", "PathFindFileNameA"),
    ("shlwapi.dll", "PathFindFileNameW"),
    ("shlwapi.dll", "PathFindExtensionA"),
    ("shlwapi.dll", "PathRemoveFileSpecA"),
    ("shlwapi.dll", "PathStripPathA"),
    ("shlwapi.dll", "PathStripPathW"),
    ("shlwapi.dll", "PathRenameExtensionA"),
    ("shlwapi.dll", "PathRenameExtensionW"),
    ("shlwapi.dll", "PathAddBackslashA"),
    ("shlwapi.dll", "PathAddBackslashW"),
    ("shlwapi.dll", "PathRemoveBackslashA"),
    ("shlwapi.dll", "PathRemoveBackslashW"),
    ("shlwapi.dll", "PathIsRelativeW"),
    ("shlwapi.dll", "PathIsDirectoryA"),
    ("shlwapi.dll", "PathIsDirectoryW"),
    ("shlwapi.dll", "PathFileExistsA"),
    ("shlwapi.dll", "PathMatchSpecA"),
    ("shlwapi.dll", "PathMatchSpecW"),
    ("shlwapi.dll", "StrStrA"),
    ("shlwapi.dll", "StrStrW"),
    ("shlwapi.dll", "StrStrIA"),
    ("shlwapi.dll", "StrStrIW"),
    ("shlwapi.dll", "StrChrA"),
    ("shlwapi.dll", "StrChrW"),
    ("shlwapi.dll", "StrChrIA"),
    ("shlwapi.dll", "StrChrIW"),
    ("shlwapi.dll", "StrRChrA"),
    ("shlwapi.dll", "StrRChrW"),
    ("shlwapi.dll", "StrCmpNIA"),
    ("shlwapi.dll", "StrCmpNIW"),
    ("shlwapi.dll", "StrCmpLogicalW"),
    ("shlwapi.dll", "UrlCanonicalizeA"),
    ("shlwapi.dll", "UrlCanonicalizeW"),
    ("shlwapi.dll", "UrlCombineA"),
    ("shlwapi.dll", "UrlCombineW"),
    ("shlwapi.dll", "UrlEscapeA"),
    ("shlwapi.dll", "UrlEscapeW"),
    ("shlwapi.dll", "UrlUnescapeA"),
    ("shlwapi.dll", "UrlUnescapeW"),
    ("shlwapi.dll", "UrlIsA"),
    ("shlwapi.dll", "UrlIsW"),
    ("shlwapi.dll", "SHCreateMemStream"),
    ("kernel32.dll", "GetFinalPathNameByHandleW"),
    ("kernel32.dll", "GetDiskFreeSpaceExW"),
    ("kernel32.dll", "K32GetProcessMemoryInfo"),
    ("kernel32.dll", "AddDllDirectory"),
    ("kernel32.dll", "RemoveDllDirectory"),
    ("kernel32.dll", "CreatePipe"),
    ("kernel32.dll", "GetLocaleInfoEx"),
    ("kernel32.dll", "GetUserDefaultLocaleName"),
    ("kernel32.dll", "MoveFileExW"),
    ("kernel32.dll", "PowerCreateRequest"),
    ("kernel32.dll", "PowerSetRequest"),
    ("kernel32.dll", "PowerClearRequest"),
    ("user32.dll", "OpenClipboard"),
    ("user32.dll", "CloseClipboard"),
    ("user32.dll", "EmptyClipboard"),
    ("user32.dll", "GetClipboardData"),
    ("user32.dll", "SetClipboardData"),
    ("user32.dll", "ClipCursor"),
    ("user32.dll", "GetKeyNameTextW"),
    ("user32.dll", "MapVirtualKeyW"),
    ("user32.dll", "ToUnicode"),
    ("user32.dll", "GetKeyboardState"),
    ("user32.dll", "FlashWindowEx"),
    ("user32.dll", "GetSystemMetricsForDpi"),
    ("msvcrt.dll", "strtod"),
    ("msvcrt.dll", "strtoull"),
    ("msvcrt.dll", "strtoll"),
    ("msvcrt.dll", "atoi"),
    ("msvcrt.dll", "atol"),
    ("msvcrt.dll", "atof"),
    ("msvcrt.dll", "sscanf"),
    ("msvcrt.dll", "toupper"),
    ("msvcrt.dll", "isspace"),
    ("msvcrt.dll", "isdigit"),
    ("msvcrt.dll", "isalpha"),
    ("msvcrt.dll", "isalnum"),
    ("msvcrt.dll", "strrchr"),
    ("msvcrt.dll", "strstr"),
    ("msvcrt.dll", "_strnicmp"),
    ("gdi32.dll", "GetDeviceCaps"),
    ("gdi32.dll", "GetObjectW"),
    ("gdi32.dll", "CreateFontIndirectW"),
    ("gdi32.dll", "CreateSolidBrush"),
    ("gdi32.dll", "GetStockObject"),
    ("gdi32.dll", "SetBkMode"),
    ("gdi32.dll", "SetTextColor"),
    ("ws2_32.dll", "WSAConnect"),
    ("ws2_32.dll", "getnameinfo"),
    ("ws2_32.dll", "inet_pton"),
    ("ws2_32.dll", "inet_ntop"),
    ("ole32.dll", "OleInitialize"),
    ("ole32.dll", "OleUninitialize"),
    ("ole32.dll", "CoTaskMemRealloc"),
    ("combase.dll", "RoGetActivationFactory"),
    ("ole32.dll", "RoGetActivationFactory"),
    ("combase.dll", "CoIncrementMTAUsage"),
    ("ole32.dll", "CoIncrementMTAUsage"),
    ("combase.dll", "CoDecrementMTAUsage"),
    ("ole32.dll", "CoDecrementMTAUsage"),
    ("ole32.dll", "RegisterDragDrop"),
    ("ole32.dll", "RevokeDragDrop"),
    ("ole32.dll", "ReleaseStgMedium"),
    ("ntdll.dll", "NtQueryInformationFile"),
    ("combase.dll", "WindowsCreateString"),
    ("combase.dll", "WindowsCreateStringReference"),
    ("combase.dll", "WindowsDeleteString"),
    ("combase.dll", "WindowsDuplicateString"),
    ("combase.dll", "WindowsGetStringRawBuffer"),
    ("combase.dll", "WindowsGetStringLen"),
    ("combase.dll", "CoCreateFreeThreadedMarshaler"),
    ("kernel32.dll", "OpenProcessToken"),
    ("advapi32.dll", "OpenProcessToken"),
    ("advapi32.dll", "GetTokenInformation"),
    ("advapi32.dll", "AdjustTokenPrivileges"),
    ("advapi32.dll", "GetSidSubAuthority"),
    ("advapi32.dll", "GetSidSubAuthorityCount"),
    ("advapi32.dll", "AllocateAndInitializeSid"),
    ("advapi32.dll", "CheckTokenMembership"),
    ("advapi32.dll", "FreeSid"),
    ("advapi32.dll", "LookupPrivilegeValueW"),
    ("advapi32.dll", "RegQueryInfoKeyW"),
    ("advapi32.dll", "RegOpenKeyW"),
    ("advapi32.dll", "GetCurrentHwProfileA"),
    ("opengl32.dll", "wglCreateContext"),
    ("opengl32.dll", "wglDeleteContext"),
    ("opengl32.dll", "wglGetCurrentContext"),
    ("opengl32.dll", "wglGetProcAddress"),
    ("opengl32.dll", "wglMakeCurrent"),
    ("msvcrt.dll", "_close"),
    ("msvcrt.dll", "_localtime64"),
    ("msvcrt.dll", "_lock"),
    ("msvcrt.dll", "_open_osfhandle"),
    ("msvcrt.dll", "_strtoi64"),
    ("msvcrt.dll", "_strtoui64"),
    ("msvcrt.dll", "_time64"),
    ("msvcrt.dll", "_unlock"),
    ("msvcrt.dll", "_rmdir"),
    ("msvcrt.dll", "_wmkdir"),
    ("msvcrt.dll", "_wremove"),
    ("msvcrt.dll", "_wrmdir"),
    ("msvcrt.dll", "isprint"),
    ("msvcrt.dll", "isxdigit"),
    ("msvcrt.dll", "mbstowcs"),
    ("msvcrt.dll", "wcstombs"),
    ("ucrtbase.dll", "_seh_filter_dll"),
    ("ucrtbase.dll", "_hypot"),
    ("ucrtbase.dll", "cosh"),
    ("ucrtbase.dll", "coshf"),
    ("ucrtbase.dll", "fma"),
    ("ucrtbase.dll", "fmaf"),
    ("ucrtbase.dll", "log1p"),
    ("ucrtbase.dll", "log1pf"),
    ("ucrtbase.dll", "sinh"),
    ("ucrtbase.dll", "sinhf"),
    ("kernel32.dll", "CreateProcessA"),
    ("kernel32.dll", "CreateProcessW"),
    ("kernel32.dll", "DeleteProcThreadAttributeList"),
    ("kernel32.dll", "GetConsoleWindow"),
    ("kernel32.dll", "GetExitCodeProcess"),
    ("kernel32.dll", "GetLargePageMinimum"),
    ("kernel32.dll", "InitializeProcThreadAttributeList"),
    ("kernel32.dll", "K32EnumProcessModules"),
    ("kernel32.dll", "K32GetMappedFileNameW"),
    ("kernel32.dll", "K32GetModuleBaseNameA"),
    ("kernel32.dll", "QueryDosDeviceW"),
    ("kernel32.dll", "SetDllDirectoryA"),
    ("kernel32.dll", "SetHandleInformation"),
    ("kernel32.dll", "UpdateProcThreadAttribute"),
    ("kernel32.dll", "DisableThreadLibraryCalls"),
    ("kernel32.dll", "SetThreadErrorMode"),
    ("setupapi.dll", "SetupDiDestroyDeviceInfoList"),
    ("setupapi.dll", "SetupDiEnumDeviceInfo"),
    ("setupapi.dll", "SetupDiGetClassDevsW"),
    ("setupapi.dll", "SetupDiGetDeviceRegistryPropertyW"),
    ("oleaut32.dll", "GetErrorInfo"),
    ("oleaut32.dll", "SetErrorInfo"),
    ("user32.dll", "GetClassInfoExA"),
    ("vcruntime140.dll", "__std_type_info_destroy_list"),
    ("dwmapi.dll", "DwmEnableBlurBehindWindow"),
    ("shell32.dll", "DragAcceptFiles"),
    ("shell32.dll", "SHChangeNotify"),
    ("shell32.dll", "SHCreateItemFromParsingName"),
    ("shell32.dll", "SHFileOperationW"),
    ("shell32.dll", "SHGetPropertyStoreForWindow"),
    ("shell32.dll", "SetCurrentProcessExplicitAppUserModelID"),
    ("shell32.dll", "Shell_NotifyIconGetRect"),
    ("shell32.dll", "Shell_NotifyIconW"),
    ("shlwapi.dll", "AssocQueryStringA"),
    ("shlwapi.dll", "QISearch"),
    ("shlwapi.dll", "SHLoadIndirectString"),
    ("shlwapi.dll", "SHStrDupW"),
    ("oleaut32.dll", "SafeArrayCreateVector"),
    ("oleaut32.dll", "SafeArrayPutElement"),
    ("oleaut32.dll", "SysAllocStringLen"),
    ("kernel32.dll", "SetErrorMode"),
    ("kernel32.dll", "CompareStringOrdinal"),
    ("kernel32.dll", "GetFileTime"),
    ("kernel32.dll", "SystemTimeToFileTime"),
    ("kernel32.dll", "FileTimeToSystemTime"),
    ("kernel32.dll", "FileTimeToLocalFileTime"),
    ("kernel32.dll", "CompareFileTime"),
    ("kernel32.dll", "GetSystemTime"),
    ("kernel32.dll", "GetLocalTime"),
    ("kernel32.dll", "GetLongPathNameW"),
    ("kernel32.dll", "GetShortPathNameW"),
    ("kernel32.dll", "GetDriveTypeW"),
    ("kernel32.dll", "GetLogicalDrives"),
    ("kernel32.dll", "GetVolumeInformationW"),
    ("kernel32.dll", "SetStdHandle"),
    ("kernel32.dll", "AttachConsole"),
    ("kernel32.dll", "GetConsoleScreenBufferInfo"),
    ("kernel32.dll", "SetConsoleTextAttribute"),
    ("kernel32.dll", "SetConsoleCP"),
    ("kernel32.dll", "SetConsoleOutputCP"),
    ("kernel32.dll", "SetConsoleCtrlHandler"),
    ("kernel32.dll", "GetConsoleProcessList"),
    ("kernel32.dll", "GetCurrentProcessorNumber"),
    ("kernel32.dll", "SetThreadAffinityMask"),
    ("kernel32.dll", "SetThreadIdealProcessor"),
    ("kernel32.dll", "AreFileApisANSI"),
    ("kernel32.dll", "GlobalSize"),
    ("kernel32.dll", "SetFileAttributesW"),
    ("kernel32.dll", "GetUserDefaultUILanguage"),
    ("user32.dll", "CallWindowProcW"),
    ("user32.dll", "GetPropW"),
    ("user32.dll", "SetPropW"),
    ("user32.dll", "RemovePropW"),
    ("user32.dll", "GetMessageTime"),
    ("user32.dll", "GetMessageExtraInfo"),
    ("user32.dll", "GetDoubleClickTime"),
    ("user32.dll", "TrackMouseEvent"),
    ("user32.dll", "GetDisplayConfigBufferSizes"),
    ("user32.dll", "QueryDisplayConfig"),
    ("user32.dll", "DisplayConfigGetDeviceInfo"),
    ("user32.dll", "GetRawInputDeviceList"),
    ("user32.dll", "GetRawInputDeviceInfoA"),
    ("user32.dll", "GetRawInputDeviceInfoW"),
    ("user32.dll", "GetRawInputBuffer"),
    ("user32.dll", "DisableProcessWindowsGhosting"),
    ("user32.dll", "IsProcessDPIAware"),
    ("user32.dll", "GetWindowThreadProcessId"),
    ("user32.dll", "GetWindowTextLengthW"),
    ("user32.dll", "GetWindowTextW"),
    ("user32.dll", "IsWindowVisible"),
    ("user32.dll", "IsZoomed"),
    ("user32.dll", "SetFocus"),
    ("user32.dll", "SetForegroundWindow"),
    ("user32.dll", "GetParent"),
    ("user32.dll", "CreateCaret"),
    ("user32.dll", "SetCaretPos"),
    ("user32.dll", "DestroyCaret"),
    ("user32.dll", "CreateIconIndirect"),
    ("user32.dll", "DestroyIcon"),
    ("kernel32.dll", "ConnectNamedPipe"),
    ("kernel32.dll", "PeekNamedPipe"),
    ("kernel32.dll", "SetNamedPipeHandleState"),
    ("kernel32.dll", "DeviceIoControl"),
    ("kernel32.dll", "CopyFileExW"),
    ("kernel32.dll", "MoveFileW"),
    ("kernel32.dll", "MoveFileExA"),
    ("kernel32.dll", "ReplaceFileW"),
    ("kernel32.dll", "CreateSymbolicLinkW"),
    ("kernel32.dll", "GetTempFileNameA"),
    ("kernel32.dll", "SearchPathW"),
    ("kernel32.dll", "GetLocaleInfoW"),
    ("kernel32.dll", "LCIDToLocaleName"),
    ("kernel32.dll", "LocaleNameToLCID"),
    ("kernel32.dll", "GetUserGeoID"),
    ("kernel32.dll", "GetGeoInfoW"),
    ("kernel32.dll", "K32GetModuleFileNameExA"),
    ("kernel32.dll", "K32GetModuleFileNameExW"),
    ("kernel32.dll", "K32GetModuleInformation"),
    ("kernel32.dll", "K32GetPerformanceInfo"),
    ("kernel32.dll", "QueryFullProcessImageNameW"),
    ("kernel32.dll", "GetProcessTimes"),
    ("kernel32.dll", "GetThreadTimes"),
    ("kernel32.dll", "SetPriorityClass"),
    ("kernel32.dll", "TerminateThread"),
    ("msvcrt.dll", "_assert"),
    ("msvcrt.dll", "_chsize"),
    ("msvcrt.dll", "_fstat"),
    ("msvcrt.dll", "_getmaxstdio"),
    ("msvcrt.dll", "_getpid"),
    ("msvcrt.dll", "_gmtime64"),
    ("msvcrt.dll", "_itoa_s"),
    ("msvcrt.dll", "_memicmp"),
    ("msvcrt.dll", "_nextafter"),
    ("msvcrt.dll", "_open"),
    ("msvcrt.dll", "_set_error_mode"),
    ("msvcrt.dll", "_setmaxstdio"),
    ("msvcrt.dll", "_tzset"),
    ("msvcrt.dll", "_vsnprintf_s"),
    ("msvcrt.dll", "_wfsopen"),
    ("msvcrt.dll", "clock"),
    ("msvcrt.dll", "fwprintf"),
    ("msvcrt.dll", "perror"),
    ("msvcrt.dll", "remove"),
    ("msvcrt.dll", "rewind"),
    ("msvcrt.dll", "setbuf"),
    ("msvcrt.dll", "strcat"),
    ("msvcrt.dll", "strcspn"),
    ("msvcrt.dll", "strncat"),
    ("msvcrt.dll", "strpbrk"),
    ("msvcrt.dll", "wcscpy"),
    ("msvcrt.dll", "wcscpy_s"),
    ("msvcrt.dll", "wcstol"),
    ("gdi32.dll", "ChoosePixelFormat"),
    ("gdi32.dll", "CombineRgn"),
    ("gdi32.dll", "CreateBitmap"),
    ("gdi32.dll", "CreatePolygonRgn"),
    ("gdi32.dll", "CreateRectRgn"),
    ("gdi32.dll", "GetDIBits"),
    ("gdi32.dll", "GetPixel"),
    ("gdi32.dll", "SetDIBitsToDevice"),
    ("gdi32.dll", "SetPixelFormat"),
    ("gdi32.dll", "SwapBuffers"),
    ("ws2_32.dll", "getaddrinfo"),
    ("ws2_32.dll", "freeaddrinfo"),
    ("user32.dll", "ActivateKeyboardLayout"),
    ("user32.dll", "AllowSetForegroundWindow"),
    ("user32.dll", "AttachThreadInput"),
    ("user32.dll", "CallNextHookEx"),
    ("user32.dll", "CloseTouchInputHandle"),
    ("user32.dll", "CreateIconFromResourceEx"),
    ("user32.dll", "CreatePopupMenu"),
    ("user32.dll", "DestroyMenu"),
    ("user32.dll", "DialogBoxIndirectParamW"),
    ("user32.dll", "DrawTextW"),
    ("user32.dll", "EndDialog"),
    ("user32.dll", "EnumChildWindows"),
    ("user32.dll", "EnumWindows"),
    ("user32.dll", "GetDCEx"),
    ("user32.dll", "GetDlgItem"),
    ("user32.dll", "GetKeyboardLayout"),
    ("user32.dll", "GetKeyboardLayoutList"),
    ("user32.dll", "GetMenuItemCount"),
    ("user32.dll", "GetMenuItemInfoW"),
    ("user32.dll", "GetMenuItemRect"),
    ("user32.dll", "GetPointerPenInfo"),
    ("user32.dll", "GetPointerType"),
    ("user32.dll", "GetTouchInputInfo"),
    ("user32.dll", "GetUpdateRect"),
    ("user32.dll", "InsertMenuItemW"),
    ("user32.dll", "IsClipboardFormatAvailable"),
    ("user32.dll", "LogicalToPhysicalPointForPerMonitorDPI"),
    ("user32.dll", "MapVirtualKeyA"),
    ("user32.dll", "MapVirtualKeyExA"),
    ("user32.dll", "MessageBeep"),
    ("user32.dll", "PhysicalToLogicalPointForPerMonitorDPI"),
    ("user32.dll", "PostThreadMessageW"),
    ("user32.dll", "RegisterClipboardFormatA"),
    ("user32.dll", "RegisterDeviceNotificationW"),
    ("user32.dll", "RegisterTouchWindow"),
    ("user32.dll", "RemoveMenu"),
    ("user32.dll", "SendInput"),
    ("user32.dll", "SetMenuInfo"),
    ("user32.dll", "SetMenuItemInfoW"),
    ("user32.dll", "SetWindowDisplayAffinity"),
    ("user32.dll", "SetWindowRgn"),
    ("user32.dll", "SetWindowsHookExA"),
    ("user32.dll", "SystemParametersInfoA"),
    ("user32.dll", "ToUnicodeEx"),
    ("user32.dll", "TrackPopupMenuEx"),
    ("user32.dll", "UnhookWindowsHookEx"),
    ("user32.dll", "UnregisterDeviceNotification"),
    ("user32.dll", "WindowFromDC"),
    ("user32.dll", "WindowFromPoint"),
    ("mfplat.dll", "MFStartup"),
    ("mfplat.dll", "MFShutdown"),
    ("mfplat.dll", "MFLockPlatform"),
    ("mfplat.dll", "MFUnlockPlatform"),
    ("mfplat.dll", "MFCreateAttributes"),
    ("mfplat.dll", "MFCreateMediaType"),
    ("mfplat.dll", "MFCreateMemoryBuffer"),
    ("mfplat.dll", "MFCreateAlignedMemoryBuffer"),
    ("mfplat.dll", "MFCreateSample"),
    ("mfplat.dll", "MFCreateAsyncResult"),
    ("mfplat.dll", "MFTEnumEx"),
    ("mfplat.dll", "MFTEnum"),
    ("mfplat.dll", "MFCreateFile"),
    ("mfreadwrite.dll", "MFCreateSourceReaderFromURL"),
    ("mfreadwrite.dll", "MFCreateSourceReaderFromByteStream"),
    ("mfreadwrite.dll", "MFCreateSinkWriterFromURL"),
    ("mfreadwrite.dll", "MFCreateSinkWriterFromMediaSink"),
    ("windowscodecs.dll", "WICCreateImagingFactory_Proxy"),
    ("windowscodecs.dll", "WICConvertBitmapSource"),
    ("kernel32.dll", "FindResourceA"),
    ("kernel32.dll", "FindResourceW"),
    ("kernel32.dll", "FindResourceExA"),
    ("kernel32.dll", "FindResourceExW"),
    ("kernel32.dll", "LoadResource"),
    ("kernel32.dll", "SizeofResource"),
    ("kernel32.dll", "LockResource"),
    ("kernel32.dll", "FreeResource"),
    ("kernel32.dll", "EnumResourceNamesW"),
    ("kernelbase.dll", "FindResourceA"),
    ("kernelbase.dll", "FindResourceW"),
    ("kernelbase.dll", "FindResourceExA"),
    ("kernelbase.dll", "FindResourceExW"),
    ("kernelbase.dll", "LoadResource"),
    ("kernelbase.dll", "SizeofResource"),
    ("kernelbase.dll", "LockResource"),
    ("kernelbase.dll", "FreeResource"),
    ("kernelbase.dll", "EnumResourceNamesW"),
    ("winhttp.dll", "WinHttpCheckPlatform"),
    ("winhttp.dll", "WinHttpOpen"),
    ("winhttp.dll", "WinHttpConnect"),
    ("winhttp.dll", "WinHttpOpenRequest"),
    ("winhttp.dll", "WinHttpCloseHandle"),
    ("winhttp.dll", "WinHttpSetTimeouts"),
    ("winhttp.dll", "WinHttpSetOption"),
    ("winhttp.dll", "WinHttpQueryOption"),
    ("winhttp.dll", "WinHttpAddRequestHeaders"),
    ("winhttp.dll", "WinHttpSendRequest"),
    ("winhttp.dll", "WinHttpWriteData"),
    ("winhttp.dll", "WinHttpReceiveResponse"),
    ("winhttp.dll", "WinHttpQueryHeaders"),
    ("winhttp.dll", "WinHttpQueryDataAvailable"),
    ("winhttp.dll", "WinHttpReadData"),
    ("winhttp.dll", "WinHttpCrackUrl"),
    ("winhttp.dll", "WinHttpCreateUrl"),
    ("winhttp.dll", "WinHttpGetIEProxyConfigForCurrentUser"),
    ("winhttp.dll", "WinHttpGetDefaultProxyConfiguration"),
    ("winhttp.dll", "WinHttpWebSocketCompleteUpgrade"),
    ("winhttp.dll", "WinHttpWebSocketSend"),
    ("winhttp.dll", "WinHttpWebSocketReceive"),
    ("winhttp.dll", "WinHttpWebSocketShutdown"),
    ("winhttp.dll", "WinHttpWebSocketClose"),
    ("winhttp.dll", "WinHttpWebSocketQueryCloseStatus"),
    ("wininet.dll", "InternetGetConnectedState"),
    ("wininet.dll", "InternetCheckConnectionA"),
    ("wininet.dll", "InternetCheckConnectionW"),
    ("wininet.dll", "InternetOpenA"),
    ("wininet.dll", "InternetOpenW"),
    ("wininet.dll", "InternetConnectA"),
    ("wininet.dll", "InternetConnectW"),
    ("wininet.dll", "HttpOpenRequestA"),
    ("wininet.dll", "HttpOpenRequestW"),
    ("wininet.dll", "InternetOpenUrlA"),
    ("wininet.dll", "InternetOpenUrlW"),
    ("wininet.dll", "HttpAddRequestHeadersA"),
    ("wininet.dll", "HttpAddRequestHeadersW"),
    ("wininet.dll", "HttpSendRequestA"),
    ("wininet.dll", "HttpSendRequestW"),
    ("wininet.dll", "HttpQueryInfoA"),
    ("wininet.dll", "HttpQueryInfoW"),
    ("wininet.dll", "InternetQueryDataAvailable"),
    ("wininet.dll", "InternetReadFile"),
    ("wininet.dll", "InternetSetOptionA"),
    ("wininet.dll", "InternetSetOptionW"),
    ("wininet.dll", "InternetQueryOptionA"),
    ("wininet.dll", "InternetQueryOptionW"),
    ("wininet.dll", "InternetCloseHandle"),
    ("wininet.dll", "InternetCrackUrlA"),
    ("wininet.dll", "InternetCrackUrlW"),
    ("secur32.dll", "GetUserNameExA"),
    ("secur32.dll", "GetUserNameExW"),
    ("secur32.dll", "GetComputerObjectNameA"),
    ("secur32.dll", "GetComputerObjectNameW"),
    ("secur32.dll", "AcquireCredentialsHandleA"),
    ("secur32.dll", "AcquireCredentialsHandleW"),
    ("secur32.dll", "FreeCredentialsHandle"),
    ("secur32.dll", "InitializeSecurityContextA"),
    ("secur32.dll", "InitializeSecurityContextW"),
    ("secur32.dll", "DeleteSecurityContext"),
    ("secur32.dll", "QueryContextAttributesA"),
    ("secur32.dll", "QueryContextAttributesW"),
    ("secur32.dll", "EnumerateSecurityPackagesA"),
    ("secur32.dll", "EnumerateSecurityPackagesW"),
    ("secur32.dll", "QuerySecurityPackageInfoA"),
    ("secur32.dll", "QuerySecurityPackageInfoW"),
    ("secur32.dll", "FreeContextBuffer"),
    ("sspicli.dll", "GetUserNameExA"),
    ("sspicli.dll", "GetUserNameExW"),
    ("sspicli.dll", "GetComputerObjectNameA"),
    ("sspicli.dll", "GetComputerObjectNameW"),
    ("sspicli.dll", "AcquireCredentialsHandleA"),
    ("sspicli.dll", "AcquireCredentialsHandleW"),
    ("sspicli.dll", "FreeCredentialsHandle"),
    ("sspicli.dll", "InitializeSecurityContextA"),
    ("sspicli.dll", "InitializeSecurityContextW"),
    ("sspicli.dll", "DeleteSecurityContext"),
    ("sspicli.dll", "QueryContextAttributesA"),
    ("sspicli.dll", "QueryContextAttributesW"),
    ("sspicli.dll", "EnumerateSecurityPackagesA"),
    ("sspicli.dll", "EnumerateSecurityPackagesW"),
    ("sspicli.dll", "QuerySecurityPackageInfoA"),
    ("sspicli.dll", "QuerySecurityPackageInfoW"),
    ("sspicli.dll", "FreeContextBuffer"),
    ("userenv.dll", "GetUserProfileDirectoryA"),
    ("userenv.dll", "GetUserProfileDirectoryW"),
    ("userenv.dll", "GetDefaultUserProfileDirectoryA"),
    ("userenv.dll", "GetDefaultUserProfileDirectoryW"),
    ("userenv.dll", "GetProfilesDirectoryA"),
    ("userenv.dll", "GetProfilesDirectoryW"),
    ("userenv.dll", "GetAllUsersProfileDirectoryA"),
    ("userenv.dll", "GetAllUsersProfileDirectoryW"),
    ("userenv.dll", "CreateEnvironmentBlock"),
    ("userenv.dll", "DestroyEnvironmentBlock"),
    ("netapi32.dll", "NetApiBufferAllocate"),
    ("netapi32.dll", "NetApiBufferFree"),
    ("netapi32.dll", "NetGetJoinInformation"),
    ("netapi32.dll", "NetWkstaGetInfo"),
    ("netapi32.dll", "NetUserGetInfo"),
    ("dnsapi.dll", "DnsQuery_A"),
    ("dnsapi.dll", "DnsQuery_W"),
    ("dnsapi.dll", "DnsQuery_UTF8"),
    ("dnsapi.dll", "DnsRecordListFree"),
    ("dnsapi.dll", "DnsFree"),
    ("dnsapi.dll", "DnsFlushResolverCache"),
    // Entry #127: sdl3 / raylib / wgpu-native 100% standalone HLE coverage
    ("version.dll", "GetFileVersionInfoSizeA"),
    ("version.dll", "GetFileVersionInfoA"),
    ("version.dll", "VerQueryValueA"),
    ("setupapi.dll", "SetupDiGetClassDevsA"),
    ("setupapi.dll", "SetupDiGetDeviceInstanceIdA"),
    ("setupapi.dll", "CM_Locate_DevNodeA"),
    ("setupapi.dll", "CM_Get_Parent"),
    ("setupapi.dll", "CM_Get_Device_IDA"),
    ("imm32.dll", "ImmSetCompositionStringW"),
    ("imm32.dll", "ImmGetCandidateListW"),
    ("imm32.dll", "ImmGetCompositionFontW"),
    ("imm32.dll", "ImmGetIMEFileNameA"),
    ("ole32.dll", "CLSIDFromString"),
    ("shell32.dll", "DragFinish"),
    ("shell32.dll", "DragQueryPoint"),
    ("shell32.dll", "SHBrowseForFolderW"),
    ("shell32.dll", "SHGetPathFromIDListW"),
    ("gdi32.dll", "GetPixelFormat"),
    ("gdi32.dll", "DescribePixelFormat"),
    ("gdi32.dll", "CreateDCW"),
    ("gdi32.dll", "GetDeviceGammaRamp"),
    ("gdi32.dll", "SetDeviceGammaRamp"),
    ("gdi32.dll", "GetICMProfileW"),
    ("gdi32.dll", "GetTextMetricsW"),
    ("gdi32.dll", "GetTextExtentPoint32A"),
    ("gdi32.dll", "SetPixel"),
    ("kernel32.dll", "SetThreadExecutionState"),
    ("kernel32.dll", "SetEndOfFile"),
    ("kernel32.dll", "GetStringTypeW"),
    ("kernel32.dll", "ReadConsoleW"),
    ("kernel32.dll", "LCMapStringW"),
    ("kernel32.dll", "CompareStringW"),
    ("kernel32.dll", "CompareStringA"),
    ("kernel32.dll", "UnhandledExceptionFilter"),
    ("kernel32.dll", "SystemTimeToTzSpecificLocalTime"),
    ("kernel32.dll", "RtlPcToFileHeader"),
    ("kernel32.dll", "GetLocaleInfoA"),
    ("kernel32.dll", "GetSystemPowerStatus"),
    ("kernel32.dll", "GenerateConsoleCtrlEvent"),
    ("kernel32.dll", "IsWow64Process"),
    ("kernel32.dll", "MulDiv"),
    ("kernel32.dll", "FreeLibraryAndExitThread"),
    ("user32.dll", "BringWindowToTop"),
    ("user32.dll", "ChangeDisplaySettingsExW"),
    ("user32.dll", "ChangeWindowMessageFilterEx"),
    ("user32.dll", "CheckMenuItem"),
    ("user32.dll", "CreateIconFromResource"),
    ("user32.dll", "DeleteMenu"),
    ("user32.dll", "DestroyCursor"),
    ("user32.dll", "EnableMenuItem"),
    ("user32.dll", "EnableWindow"),
    ("user32.dll", "EnumClipboardFormats"),
    ("user32.dll", "EnumDisplayDevicesW"),
    ("user32.dll", "EnumDisplaySettingsExW"),
    ("user32.dll", "FlashWindow"),
    ("user32.dll", "GetActiveWindow"),
    ("user32.dll", "GetClassInfoExW"),
    ("user32.dll", "GetClassLongPtrW"),
    ("user32.dll", "GetClipCursor"),
    ("user32.dll", "GetClipboardFormatNameA"),
    ("user32.dll", "GetClipboardSequenceNumber"),
    ("user32.dll", "GetDesktopWindow"),
    ("user32.dll", "GetFocus"),
    ("user32.dll", "GetLayeredWindowAttributes"),
    ("user32.dll", "GetMenu"),
    ("user32.dll", "GetMessagePos"),
    ("user32.dll", "GetQueueStatus"),
    ("user32.dll", "GetWindowPlacement"),
    ("user32.dll", "InsertMenuW"),
    ("user32.dll", "IntersectRect"),
    ("user32.dll", "LoadImageW"),
    ("user32.dll", "MonitorFromPoint"),
    ("user32.dll", "OffsetRect"),
    ("user32.dll", "PtInRect"),
    ("user32.dll", "RegisterClipboardFormatW"),
    ("user32.dll", "RegisterWindowMessageA"),
    ("user32.dll", "RegisterWindowMessageW"),
    ("user32.dll", "SetActiveWindow"),
    ("user32.dll", "SetLayeredWindowAttributes"),
    ("user32.dll", "SetParent"),
    ("user32.dll", "SetRect"),
    ("user32.dll", "SetRectEmpty"),
    ("user32.dll", "SetWindowPlacement"),
    ("user32.dll", "SetWindowsHookExW"),
    ("user32.dll", "TrackPopupMenu"),
    ("user32.dll", "ValidateRect"),
    ("user32.dll", "WaitMessage"),
    // Entry #128: Alacritty 100% standalone HLE coverage + Entry #126 wintrust/imagehlp
    ("kernel32.dll", "GetProcessId"),
    ("kernel32.dll", "RegisterWaitForSingleObject"),
    ("kernel32.dll", "UnregisterWait"),
    ("kernel32.dll", "ReadDirectoryChangesW"),
    ("kernel32.dll", "WriteFileEx"),
    ("kernel32.dll", "GetWindowsDirectoryW"),
    ("kernel32.dll", "CreatePseudoConsole"),
    ("kernel32.dll", "ResizePseudoConsole"),
    ("kernel32.dll", "ClosePseudoConsole"),
    ("advapi32.dll", "RevertToSelf"),
    ("advapi32.dll", "ImpersonateAnonymousToken"),
    ("ntdll.dll", "NtOpenFile"),
    ("ntdll.dll", "NtCreateNamedPipeFile"),
    ("opengl32.dll", "wglShareLists"),
    ("opengl32.dll", "wglGetCurrentDC"),
    ("opengl32.dll", "wglCreateContextAttribsARB"),
    ("opengl32.dll", "wglChoosePixelFormatARB"),
    ("opengl32.dll", "wglGetPixelFormatAttribivARB"),
    ("opengl32.dll", "wglGetPixelFormatAttribfvARB"),
    ("opengl32.dll", "wglGetExtensionsStringARB"),
    ("opengl32.dll", "wglGetExtensionsStringEXT"),
    ("opengl32.dll", "wglSwapIntervalEXT"),
    ("opengl32.dll", "wglGetSwapIntervalEXT"),
    ("opengl32.dll", "wglMakeContextCurrentARB"),
    ("opengl32.dll", "wglGetCurrentReadDCARB"),
    ("opengl32.dll", "wglCopyContext"),
    ("opengl32.dll", "wglCreateLayerContext"),
    ("opengl32.dll", "wglDescribeLayerPlane"),
    ("opengl32.dll", "wglSwapLayerBuffers"),
    ("opengl32.dll", "wglUseFontBitmapsA"),
    ("opengl32.dll", "wglUseFontBitmapsW"),
    ("opengl32.dll", "wglUseFontOutlinesA"),
    ("opengl32.dll", "wglUseFontOutlinesW"),
    ("user32.dll", "GetClassNameW"),
    ("user32.dll", "RedrawWindow"),
    ("user32.dll", "MonitorFromRect"),
    ("user32.dll", "MapVirtualKeyExW"),
    ("user32.dll", "MsgWaitForMultipleObjectsEx"),
    ("user32.dll", "GetSystemMenu"),
    ("user32.dll", "InvalidateRgn"),
    ("imm32.dll", "ImmAssociateContextEx"),
    ("ucrtbase.dll", "_hypotf"),
    ("wintrust.dll", "WinVerifyTrust"),
    ("wintrust.dll", "WinVerifyTrustEx"),
    ("wintrust.dll", "WTHelperProvDataFromStateData"),
    ("wintrust.dll", "WTHelperGetProvSignerFromChain"),
    ("wintrust.dll", "WTHelperGetProvCertFromChain"),
    ("wintrust.dll", "CryptCATAdminAcquireContext"),
    ("wintrust.dll", "CryptCATAdminAcquireContext2"),
    ("wintrust.dll", "CryptCATAdminReleaseContext"),
    ("wintrust.dll", "CryptCATAdminEnumCatalogFromHash"),
    ("wintrust.dll", "CryptCATAdminReleaseCatalogContext"),
    ("wintrust.dll", "CryptCATCatalogInfoFromContext"),
    ("imagehlp.dll", "CheckSumMappedFile"),
    ("imagehlp.dll", "ImageNtHeader"),
    ("imagehlp.dll", "MakeSureDirectoryPathExists"),
    // Entry #129: ripgrep + jq 100% standalone Linux HLE coverage
    ("kernel32.dll", "GetComputerNameExW"),
    ("ntdll.dll", "NtQueryVolumeInformationFile"),
    ("shlwapi.dll", "PathIsRelativeA"),
    ("ucrtbase.dll", "mbrtowc"),
    ("ucrtbase.dll", "mbsrtowcs"),
    ("ucrtbase.dll", "wcrtomb"),
    ("ucrtbase.dll", "__p__environ"),
    ("ucrtbase.dll", "__p__wenviron"),
    ("ucrtbase.dll", "_fullpath"),
    ("ucrtbase.dll", "_lock_file"),
    ("ucrtbase.dll", "_stat64"),
    ("ucrtbase.dll", "_unlock_file"),
    ("ucrtbase.dll", "_j0"),
    ("ucrtbase.dll", "_j1"),
    ("ucrtbase.dll", "_jn"),
    ("ucrtbase.dll", "_y0"),
    ("ucrtbase.dll", "_y1"),
    ("ucrtbase.dll", "_yn"),
    ("ucrtbase.dll", "acosh"),
    ("ucrtbase.dll", "asinh"),
    ("ucrtbase.dll", "atanh"),
    ("ucrtbase.dll", "erf"),
    ("ucrtbase.dll", "erfc"),
    ("ucrtbase.dll", "expm1"),
    ("ucrtbase.dll", "fdim"),
    ("ucrtbase.dll", "fmax"),
    ("ucrtbase.dll", "fmin"),
    ("ucrtbase.dll", "frexp"),
    ("ucrtbase.dll", "logb"),
    ("ucrtbase.dll", "modf"),
    ("ucrtbase.dll", "nearbyint"),
    ("ucrtbase.dll", "nextafter"),
    ("ucrtbase.dll", "remainder"),
    ("ucrtbase.dll", "tgamma"),
    ("ucrtbase.dll", "__intrinsic_setjmp"),
    ("ucrtbase.dll", "raise"),
    ("ucrtbase.dll", "__stdio_common_vfprintf"),
    ("ucrtbase.dll", "__stdio_common_vsprintf"),
    ("ucrtbase.dll", "_isatty"),
    ("ucrtbase.dll", "_setmode"),
    ("ucrtbase.dll", "clearerr"),
    ("ucrtbase.dll", "strspn"),
    ("ucrtbase.dll", "wcsnlen"),
    ("ucrtbase.dll", "__daylight"),
    ("ucrtbase.dll", "__timezone"),
    ("ucrtbase.dll", "__tzname"),
    ("ucrtbase.dll", "_localtime64_s"),
    ("ucrtbase.dll", "_mkgmtime64"),
    ("ucrtbase.dll", "_mktime64"),
    ("ucrtbase.dll", "rand_s"),
    // Entry #139: glfw3.dll, fd.exe, bat.exe, duckdb.exe 100% standalone Linux HLE coverage
    ("vcruntime140.dll", "strstr"),
    ("ucrtbase.dll", "__stdio_common_vsscanf"),
    ("ucrtbase.dll", "fmaxf"),
    ("ucrtbase.dll", "fminf"),
    ("msvcrt.dll", "strtok"),
    ("ntdll.dll", "RtlPcToFileHeader"),
    ("advapi32.dll", "IsValidSid"),
    ("advapi32.dll", "GetSidIdentifierAuthority"),
    ("advapi32.dll", "EqualSid"),
    ("advapi32.dll", "IsWellKnownSid"),
    ("advapi32.dll", "ImpersonateSelf"),
    ("advapi32.dll", "OpenThreadToken"),
    ("advapi32.dll", "MapGenericMask"),
    ("advapi32.dll", "GetNamedSecurityInfoW"),
    ("advapi32.dll", "AccessCheck"),
    ("advapi32.dll", "SystemFunction036"),
    ("kernel32.dll", "GetConsoleCP"),
    ("kernel32.dll", "GetNumberOfConsoleInputEvents"),
    ("kernel32.dll", "ReadConsoleInputW"),
    ("kernel32.dll", "CreateConsoleScreenBuffer"),
    ("kernel32.dll", "SetConsoleActiveScreenBuffer"),
    ("kernel32.dll", "SetConsoleCursorPosition"),
    ("kernel32.dll", "SetConsoleCursorInfo"),
    ("kernel32.dll", "SetConsoleWindowInfo"),
    ("kernel32.dll", "FillConsoleOutputCharacterA"),
    ("kernel32.dll", "FillConsoleOutputAttribute"),
    ("kernel32.dll", "WriteConsoleOutputCharacterW"),
    ("kernel32.dll", "ReadConsoleOutputCharacterW"),
    ("kernel32.dll", "CompareObjectHandles"),
    ("kernel32.dll", "GetPhysicallyInstalledSystemMemory"),
    ("kernel32.dll", "HeapQueryInformation"),
    ("kernel32.dll", "VirtualLock"),
    ("kernel32.dll", "GetVolumeInformationByHandleW"),
    ("kernel32.dll", "GetUserDefaultLCID"),
    ("kernel32.dll", "IsValidLocale"),
    ("kernel32.dll", "EnumSystemLocalesW"),
    ("kernel32.dll", "LCMapStringEx"),
    ("rstrtmgr.dll", "RmStartSession"),
    ("rstrtmgr.dll", "RmRegisterResources"),
    ("rstrtmgr.dll", "RmGetList"),
    ("rstrtmgr.dll", "RmEndSession"),
    ("ws2_32.dll", "WSASocketW"),
    ("ws2_32.dll", "WSAPoll"),
    // Entry #142: uv.exe 100% standalone Linux HLE coverage (29 symbols)
    ("ntdll.dll", "NtCreateFile"),
    ("ntdll.dll", "NtDeviceIoControlFile"),
    ("ntdll.dll", "NtCancelIoFileEx"),
    ("advapi32.dll", "CredWriteW"),
    ("advapi32.dll", "CredReadW"),
    ("advapi32.dll", "CredDeleteW"),
    ("advapi32.dll", "CredFree"),
    ("advapi32.dll", "RegGetValueA"),
    ("advapi32.dll", "RegDeleteTreeW"),
    ("advapi32.dll", "RegCreateKeyTransactedW"),
    ("advapi32.dll", "RegOpenKeyTransactedW"),
    ("advapi32.dll", "LookupPrivilegeValueA"),
    ("kernel32.dll", "GetConsoleCursorInfo"),
    ("kernel32.dll", "LockFileEx"),
    ("kernel32.dll", "UnlockFile"),
    ("kernel32.dll", "SetFileCompletionNotificationModes"),
    ("kernel32.dll", "CreateHardLinkW"),
    ("kernel32.dll", "UnregisterWaitEx"),
    ("kernel32.dll", "GetBinaryTypeW"),
    ("user32.dll", "SendMessageTimeoutW"),
    ("cfgmgr32.dll", "CM_Get_Device_ID_List_SizeW"),
    ("cfgmgr32.dll", "CM_Get_Device_ID_ListW"),
    ("ws2_32.dll", "WSAIoctl"),
    ("ws2_32.dll", "WSASend"),
    ("crypt32.dll", "CertOpenStore"),
    ("crypt32.dll", "CertCreateCertificateChainEngine"),
    ("crypt32.dll", "CertFreeCertificateChainEngine"),
    ("crypt32.dll", "CertSetCertificateContextProperty"),
    ("crypt32.dll", "CertAddEncodedCertificateToStore"),
    // Entry #144: ruff, zstd, hyperfine, yq, esbuild 100% standalone Linux HLE batch
    ("kernel32.dll", "ScrollConsoleScreenBufferW"),
    ("kernel32.dll", "CreateJobObjectW"),
    ("kernel32.dll", "AssignProcessToJobObject"),
    ("kernel32.dll", "QueryInformationJobObject"),
    ("kernel32.dll", "CreateWaitableTimerA"),
    ("kernel32.dll", "GetErrorMode"),
    ("kernel32.dll", "SetProcessPriorityBoost"),
    ("kernel32.dll", "WerSetFlags"),
    ("kernel32.dll", "WerGetFlags"),
    ("kernel32.dll", "AddVectoredContinueHandler"),
    ("kernel32.dll", "RemoveVectoredContinueHandler"),
    ("kernel32.dll", "RaiseFailFastException"),
    ("ntdll.dll", "RtlAddVectoredContinueHandler"),
    ("ntdll.dll", "RtlRemoveVectoredContinueHandler"),
    ("ntdll.dll", "RtlGetCurrentPeb"),
    ("msvcrt.dll", "_XcptFilter"),
    ("msvcrt.dll", "_chmod"),
    ("msvcrt.dll", "_mkdir"),
    ("msvcrt.dll", "_utime64"),
    ("msvcrt.dll", "getchar"),
    ("kernel32.dll", "Process32FirstW"),
    ("kernel32.dll", "Process32NextW"),
    ("kernel32.dll", "Process32First"),
    ("kernel32.dll", "Process32Next"),
    ("ws2_32.dll", "WSAEnumProtocolsW"),
    ("ws2_32.dll", "WSAEnumProtocolsA"),
    // Entry #145: Go Windows directory listing & NT directory query
    ("ntdll.dll", "NtQueryDirectoryFile"),
    ("ntdll.dll", "NtQueryDirectoryFileEx"),
    // Entry #147: typst, starship, delta, lazygit Win64 ABI HLE batch
    ("kernel32.dll", "GetTimeZoneInformationForYear"),
    ("kernel32.dll", "SetInformationJobObject"),
    ("kernel32.dll", "ExpandEnvironmentStringsW"),
    ("kernel32.dll", "VerifyVersionInfoA"),
    ("kernel32.dll", "UnlockFileEx"),
    ("kernel32.dll", "VirtualQueryEx"),
    ("kernel32.dll", "HeapCompact"),
    ("kernel32.dll", "GetSystemTimes"),
    ("kernel32.dll", "GetProcessIoCounters"),
    ("kernel32.dll", "ReadProcessMemory"),
    ("crypt32.dll", "CertAddCertificateContextToStore"),
    ("crypt32.dll", "CertDuplicateStore"),
    ("crypt32.dll", "CertDuplicateCertificateChain"),
    ("secur32.dll", "AcceptSecurityContext"),
    ("secur32.dll", "EncryptMessage"),
    ("secur32.dll", "DecryptMessage"),
    ("secur32.dll", "CompleteAuthToken"),
    ("secur32.dll", "LsaEnumerateLogonSessions"),
    ("secur32.dll", "LsaGetLogonSessionData"),
    ("secur32.dll", "LsaFreeReturnBuffer"),
    ("ws2_32.dll", "WSARecv"),
    ("ws2_32.dll", "WSADuplicateSocketW"),
    ("advapi32.dll", "GetUserNameW"),
    ("advapi32.dll", "CreateWellKnownSid"),
    ("advapi32.dll", "GetLengthSid"),
    ("advapi32.dll", "CopySid"),
    ("advapi32.dll", "LookupAccountSidW"),
    ("advapi32.dll", "DuplicateToken"),
    ("advapi32.dll", "DuplicateTokenEx"),
    ("advapi32.dll", "GetFileSecurityW"),
    ("advapi32.dll", "GetSecurityInfo"),
    ("advapi32.dll", "CryptAcquireContextA"),
    ("shlwapi.dll", "PathIsNetworkPathW"),
    ("setupapi.dll", "SetupDiEnumDeviceInterfaces"),
    ("setupapi.dll", "SetupDiGetDeviceInterfaceDetailW"),
    ("pdh.dll", "PdhOpenQueryA"),
    ("pdh.dll", "PdhOpenQueryW"),
    ("pdh.dll", "PdhCloseQuery"),
    ("pdh.dll", "PdhAddEnglishCounterW"),
    ("pdh.dll", "PdhRemoveCounter"),
    ("pdh.dll", "PdhCollectQueryData"),
    ("pdh.dll", "PdhGetFormattedCounterValue"),
    ("pdh.dll", "PdhEnumObjectsW"),
    ("psapi.dll", "GetModuleFileNameExW"),
    ("psapi.dll", "GetProcessMemoryInfo"),
    ("psapi.dll", "GetPerformanceInfo"),
    ("powrprof.dll", "CallNtPowerInformation"),
    ("iphlpapi.dll", "GetIfTable2"),
    ("iphlpapi.dll", "GetIfEntry2"),
    ("iphlpapi.dll", "FreeMibTable"),
    ("netapi32.dll", "NetUserEnum"),
    ("netapi32.dll", "NetUserGetLocalGroups"),
    ("ole32.dll", "CoInitializeSecurity"),
    ("ole32.dll", "CoSetProxyBlanket"),
    ("ntdll.dll", "RtlGetNtVersionNumbers"),
    ("ntdll.dll", "NtQuerySystemInformation"),
    ("ntdll.dll", "NtQueryInformationProcess"),
    ("vcruntime140.dll", "wcschr"),
    ("vcruntime140.dll", "memchr"),
    ("vcruntime140.dll", "strchr"),
    ("vcruntime140.dll", "strrchr"),
    ("msvcrt.dll", "_wtoi"),
    ("ucrtbase.dll", "_wtoi"),
    ("ucrtbase.dll", "_wtoi64"),
    ("ucrtbase.dll", "_wtof"),
    ("ucrtbase.dll", "_dsign"),
    ("ucrtbase.dll", "isupper"),
    ("ucrtbase.dll", "islower"),
    ("ucrtbase.dll", "ispunct"),
    ("ucrtbase.dll", "iscntrl"),
    ("ucrtbase.dll", "wcsncmp"),
    ("ucrtbase.dll", "_msize"),
    ("ucrtbase.dll", "_difftime64"),
    ("ucrtbase.dll", "_getdrive"),
    ("ucrtbase.dll", "_wchmod"),
    ("ucrtbase.dll", "_waccess"),
    ("ucrtbase.dll", "_chsize_s"),
    ("ucrtbase.dll", "__stdio_common_vsprintf_s"),
    ("ucrtbase.dll", "__stdio_common_vsnprintf_s"),
    ("pdh.dll", "PdhCollectQueryDataEx"),
    ("kernel32.dll", "ReOpenFile"),
    ("kernel32.dll", "RtlAddFunctionTable"),
    ("kernel32.dll", "RtlDeleteFunctionTable"),
    ("kernel32.dll", "FindFirstVolumeW"),
    ("kernel32.dll", "FindNextVolumeW"),
    ("kernel32.dll", "FindVolumeClose"),
    ("kernel32.dll", "GetVolumeNameForVolumeMountPointW"),
    ("kernel32.dll", "GetVolumePathNamesForVolumeNameW"),
    ("kernel32.dll", "GetVolumePathNameW"),
    ("kernel32.dll", "GetDiskFreeSpaceW"),
    ("kernel32.dll", "GetPriorityClass"),
    ("kernel32.dll", "GetCompressedFileSizeW"),
    ("kernel32.dll", "GetLogicalProcessorInformation"),
    ("kernel32.dll", "GetUserPreferredUILanguages"),
    ("kernel32.dll", "DisconnectNamedPipe"),
    ("iphlpapi.dll", "GetTcpTable2"),
    ("advapi32.dll", "InitializeSecurityDescriptor"),
    ("advapi32.dll", "GetSecurityDescriptorControl"),
    ("advapi32.dll", "SetSecurityDescriptorControl"),
    ("advapi32.dll", "GetSecurityDescriptorOwner"),
    ("advapi32.dll", "SetSecurityDescriptorOwner"),
    ("advapi32.dll", "GetSecurityDescriptorGroup"),
    ("advapi32.dll", "SetSecurityDescriptorGroup"),
    ("advapi32.dll", "GetSecurityDescriptorDacl"),
    ("advapi32.dll", "SetSecurityDescriptorDacl"),
    ("advapi32.dll", "GetSecurityDescriptorSacl"),
    ("advapi32.dll", "SetSecurityDescriptorSacl"),
    ("advapi32.dll", "InitializeAcl"),
    ("advapi32.dll", "GetAclInformation"),
    ("advapi32.dll", "AddAce"),
    ("advapi32.dll", "GetAce"),
    ("advapi32.dll", "GetSidLengthRequired"),
    ("advapi32.dll", "ConvertSidToStringSidW"),
    ("kernel32.dll", "TerminateJobObject"),
    ("ntdll.dll", "NtResumeProcess"),
    ("ntdll.dll", "NtSetInformationFile"),
    ("kernel32.dll", "DebugBreak"),
    ("kernel32.dll", "GetDateFormatW"),
    ("kernel32.dll", "GetTimeFormatW"),
    ("kernel32.dll", "FindFirstFileExA"),
    ("kernel32.dll", "SetFileAttributesA"),
    ("kernel32.dll", "WriteConsoleOutputA"),
    ("kernel32.dll", "GetActiveProcessorCount"),
    ("kernel32.dll", "CreateNamedPipeA"),
    ("kernel32.dll", "OpenSemaphoreA"),
    ("kernel32.dll", "CompareStringEx"),
    ("kernel32.dll", "CreateThreadpoolWork"),
    ("kernel32.dll", "SubmitThreadpoolWork"),
    ("kernel32.dll", "CloseThreadpoolWork"),
    ("kernel32.dll", "FreeLibraryWhenCallbackReturns"),
    ("kernel32.dll", "QueueUserWorkItem"),
    ("kernel32.dll", "WriteConsoleInputW"),
    ("kernel32.dll", "GetNamedPipeServerProcessId"),
    ("kernel32.dll", "GetNamedPipeClientProcessId"),
    ("kernel32.dll", "GetNamedPipeHandleStateA"),
    ("kernel32.dll", "GetCPInfoExW"),
    ("kernel32.dll", "GetVolumeInformationA"),
    ("kernel32.dll", "GetWindowsDirectoryA"),
    ("kernel32.dll", "RtlCaptureStackBackTrace"),
    ("kernel32.dll", "SearchPathA"),
    ("kernel32.dll", "CopyFileW"),
    ("kernel32.dll", "NeedCurrentDirectoryForExePathW"),
    ("kernel32.dll", "CancelSynchronousIo"),
    ("advapi32.dll", "CryptCreateHash"),
    ("advapi32.dll", "CryptHashData"),
    ("advapi32.dll", "CryptGetHashParam"),
    ("advapi32.dll", "CryptDestroyHash"),
    ("advapi32.dll", "RegEnumKeyW"),
    ("ws2_32.dll", "WSACreateEvent"),
    ("ws2_32.dll", "WSACloseEvent"),
    ("ws2_32.dll", "WSASetEvent"),
    ("ws2_32.dll", "WSAResetEvent"),
    ("ws2_32.dll", "WSAWaitForMultipleEvents"),
    ("ws2_32.dll", "WSAEventSelect"),
    ("ws2_32.dll", "WSAEnumNetworkEvents"),
    ("ws2_32.dll", "WSARecvFrom"),
    ("crypt32.dll", "PFXIsPFXBlob"),
    ("crypt32.dll", "PFXImportCertStore"),
    ("crypt32.dll", "CryptDecodeObjectEx"),
    ("crypt32.dll", "CertFindExtension"),
    ("crypt32.dll", "CryptQueryObject"),
    ("secur32.dll", "InitSecurityInterfaceW"),
    ("dbghelp.dll", "SymGetModuleBase64"),
    ("iphlpapi.dll", "if_nametoindex"),
    ("ole32.dll", "CreateBindCtx"),
    ("ole32.dll", "GetRunningObjectTable"),
    ("user32.dll", "CharPrevExA"),
    ("oleaut32.dll", "SafeArrayDestroy"),
    ("kernel32.dll", "OpenThread"),
    ("kernel32.dll", "WaitNamedPipeW"),
    ("kernel32.dll", "GetNamedPipeInfo"),
    ("kernel32.dll", "GetNumberFormatEx"),
    ("kernel32.dll", "GetCurrencyFormatEx"),
    ("kernel32.dll", "SetConsoleTitleW"),
    ("kernel32.dll", "GetTimeFormatEx"),
    ("kernel32.dll", "PeekConsoleInputW"),
    ("kernel32.dll", "FlushConsoleInputBuffer"),
    ("kernel32.dll", "GetDateFormatEx"),
    ("kernel32.dll", "ResolveLocaleName"),
    ("kernel32.dll", "GetDiskFreeSpaceA"),
    ("kernel32.dll", "LockFile"),
    ("kernel32.dll", "MapViewOfFileEx"),
    ("kernel32.dll", "CreateFileMappingFromApp"),
    ("kernel32.dll", "MapViewOfFileFromApp"),
    ("kernel32.dll", "GetSystemDefaultLangID"),
    ("ws2_32.dll", "GetNameInfoW"),
    ("ws2_32.dll", "WSASendMsg"),
    ("ws2_32.dll", "GetHostNameW"),
    ("crypt32.dll", "CertVerifyTimeValidity"),
    ("crypt32.dll", "CertGetEnhancedKeyUsage"),
    ("advapi32.dll", "EventWriteTransfer"),
    ("advapi32.dll", "EventSetInformation"),
    ("dbghelp.dll", "SymGetSearchPathW"),
    ("dbghelp.dll", "SymSetSearchPathW"),
    ("dbghelp.dll", "SymFunctionTableAccess64"),
    ("psapi.dll", "GetModuleBaseNameW"),
    ("ntdll.dll", "RtlAddGrowableFunctionTable"),
    ("ntdll.dll", "RtlGrowFunctionTable"),
    ("ntdll.dll", "RtlDeleteGrowableFunctionTable"),
    ("ncrypt.dll", "NCryptOpenStorageProvider"),
    ("ncrypt.dll", "NCryptFreeObject"),
    ("ncrypt.dll", "NCryptOpenKey"),
    ("ncrypt.dll", "NCryptGetProperty"),
    ("ncrypt.dll", "NCryptSetProperty"),
    ("ncrypt.dll", "NCryptCreatePersistedKey"),
    ("ncrypt.dll", "NCryptFinalizeKey"),
    ("ncrypt.dll", "NCryptDeleteKey"),
    ("ncrypt.dll", "NCryptExportKey"),
    // Entry #164: cli_batch9_ext (biome, lsd, xh, curl)
    ("kernel32.dll", "FlushProcessWriteBuffers"),
    ("kernel32.dll", "Module32First"),
    ("kernel32.dll", "Module32Next"),
    ("kernel32.dll", "WaitNamedPipeA"),
    ("advapi32.dll", "BuildTrusteeWithSidW"),
    ("advapi32.dll", "GetEffectiveRightsFromAclW"),
    ("iphlpapi.dll", "ConvertLengthToIpv4Mask"),
    ("iphlpapi.dll", "ConvertInterfaceLuidToIndex"),
    ("secur32.dll", "ApplyControlToken"),
    ("secur32.dll", "InitSecurityInterfaceA"),
    ("crypt32.dll", "CertGetIntendedKeyUsage"),
    ("user32.dll", "FindWindowA"),
    ("normaliz.dll", "IdnToAscii"),
    ("normaliz.dll", "IdnToUnicode"),
    ("wldap32.dll", "ber_free"),
    ("wldap32.dll", "ldap_bind_s"),
    ("wldap32.dll", "ldap_err2string"),
    ("wldap32.dll", "ldap_first_attribute"),
    ("wldap32.dll", "ldap_first_entry"),
    ("wldap32.dll", "ldap_get_dn"),
    ("wldap32.dll", "ldap_get_values_len"),
    ("wldap32.dll", "ldap_init"),
    ("wldap32.dll", "ldap_memfree"),
    ("wldap32.dll", "ldap_msgfree"),
    ("wldap32.dll", "ldap_next_attribute"),
    ("wldap32.dll", "ldap_next_entry"),
    ("wldap32.dll", "ldap_search_s"),
    ("wldap32.dll", "ldap_set_option"),
    ("wldap32.dll", "ldap_simple_bind_s"),
    ("wldap32.dll", "ldap_sslinit"),
    ("wldap32.dll", "ldap_unbind_s"),
    ("wldap32.dll", "ldap_value_free_len"),
    ("ucrtbase.dll", "_fsopen"),
    ("ucrtbase.dll", "_sopen_s"),
    ("ucrtbase.dll", "strncpy_s"),
    ("ucrtbase.dll", "_findfirst64i32"),
    ("ucrtbase.dll", "_findnext64i32"),
    ("ucrtbase.dll", "_findclose"),
    ("ucrtbase.dll", "_unlink"),
    ("ucrtbase.dll", "_byteswap_ulong"),
    ("ucrtbase.dll", "_byteswap_ushort"),
    ("ucrtbase.dll", "mbstowcs_s"),
    ("ucrtbase.dll", "wcstombs_s"),
    // Entry #165: cli_batch10_ext (pixi, mise, tldr, glow, gum, fx)
    ("advapi32.dll", "CredEnumerateW"),
    ("propsys.dll", "InitPropVariantFromStringAsVector"),
    ("kernel32.dll", "GetCurrentPackageFullName"),
    ("kernel32.dll", "Thread32First"),
    ("kernel32.dll", "Thread32Next"),
    ("ntdll.dll", "RtlDosPathNameToNtPathName_U_WithStatus"),
    ("ntdll.dll", "RtlFreeUnicodeString"),
    // Entry #168: cli_batch11_ext (jj, dprint, atuin, eza, tree-sitter, zola, zoxide, hexyl, grex, typos, sd, mlr, ast-grep)
    ("kernel32.dll", "ReadConsoleOutputW"),
    ("kernel32.dll", "WriteConsoleOutputW"),
    ("kernel32.dll", "ReadConsoleInputA"),
    ("pdh.dll", "PdhEnumObjectsA"),
    ("shlwapi.dll", "AssocQueryStringW"),
    ("ws2_32.dll", "WSAStringToAddressA"),
    ("ntdll.dll", "wcscat"),
    ("ucrtbase.dll", "lrint"),
    ("ucrtbase.dll", "scalbn"),
    ("msvcrt.dll", "__dllonexit"),
    ("msvcrt.dll", "__lconv_init"),
    // Entry #170: cli_batch12_ext (gping, dua, difft, oha, dasel, gitleaks, mkcert, restic, freeze, bacon, pueue, trip, taplo, sk)
    ("kernel32.dll", "GetLargestConsoleWindowSize"),
    ("kernel32.dll", "SetConsoleScreenBufferSize"),
    ("shell32.dll", "SHGetKnownFolderItem"),
    ("iphlpapi.dll", "IcmpCreateFile"),
    ("iphlpapi.dll", "Icmp6CreateFile"),
    ("iphlpapi.dll", "IcmpCloseHandle"),
    ("iphlpapi.dll", "IcmpSendEcho"),
    ("iphlpapi.dll", "Icmp6SendEcho2"),
    // Entry #173: cli_batch13_ext (fclones, jaq, lychee, tspin, curlie, miniserve, b3sum, scc, micro, caddy, gron, gdu, kondo, doggo, htmlq, rage)
    ("ntdll.dll", "memcmp"),
    ("ntdll.dll", "memcpy"),
    ("ntdll.dll", "memmove"),
    ("ntdll.dll", "memset"),
    ("ntdll.dll", "strlen"),
    ("ntdll.dll", "wcslen"),
    ("ntdll.dll", "log"),
    // Entry #176: cli_batch14_ext (croc, jql, fselect, websocat, minisign, yazi, bombardier, dive, ffuf, gobuster, hl, step, task, vegeta, vhs, viddy, xan, xq)
    ("advapi32.dll", "GetSecurityDescriptorLength"),
    ("kernel32.dll", "FindFirstStreamW"),
    ("kernel32.dll", "FindNextStreamW"),
    ("kernel32.dll", "GetProcessWorkingSetSizeEx"),
    ("kernel32.dll", "SetProcessWorkingSetSizeEx"),
    ("propsys.dll", "PropVariantToBSTR"),
    ("shell32.dll", "SHCreateItemFromRelativeName"),
    ("shell32.dll", "SHEmptyRecycleBinW"),
    ("shell32.dll", "SHQueryRecycleBinW"),
    ("crypt32.dll", "CryptAcquireCertificatePrivateKey"),
    ("vcruntime140.dll", "__std_terminate"),
    ("vcruntime140.dll", "__intrinsic_setjmp"),
    ("vcruntime140.dll", "longjmp"),
    ("ucrtbase.dll", "isgraph"),
    ("ucrtbase.dll", "_popen"),
    ("ucrtbase.dll", "_pclose"),
    ("ucrtbase.dll", "system"),
    ("ucrtbase.dll", "freopen"),
    ("ucrtbase.dll", "getenv_s"),
    ("ucrtbase.dll", "tmpfile"),
    ("ucrtbase.dll", "tmpnam"),
    ("ucrtbase.dll", "rename"),
    ("msvcrt.dll", "freopen"),
    ("msvcrt.dll", "tmpfile"),
    ("msvcrt.dll", "tmpnam"),
    ("msvcrt.dll", "rename"),
    // Entry #185: cli_batch15_ext (actionlint, cargo-deny, cargo-nextest, chezmoi, cue, dbmate, fend, git-cliff, grpcurl, lefthook, lf, opa, oxlint, shfmt, stern, usql, vale, wasm-tools, yj)
    ("kernel32.dll", "GetMaximumProcessorCount"),
    ("kernel32.dll", "GetMaximumProcessorGroupCount"),
    ("kernel32.dll", "OpenSemaphoreW"),
    ("kernel32.dll", "PathCchRemoveBackslash"),
    ("kernel32.dll", "PathCchRemoveFileSpec"),
    ("advapi32.dll", "OpenSCManagerW"),
    ("advapi32.dll", "EnumServicesStatusExW"),
    ("advapi32.dll", "CloseServiceHandle"),
    ("shell32.dll", "SHEvaluateSystemCommandTemplate"),
    ("vcruntime140.dll", "__std_type_info_compare"),
    ("ucrtbase.dll", "_invalid_parameter_noinfo"),
    ("ucrtbase.dll", "_set_doserrno"),
    ("ucrtbase.dll", "wcstoul"),
    ("ucrtbase.dll", "nearbyintf"),
    ("ucrtbase.dll", "rintf"),
    ("ucrtbase.dll", "remainderf"),
    ("ucrtbase.dll", "scalbnf"),
    ("ucrtbase.dll", "ilogbf"),
    ("ucrtbase.dll", "ilogb"),
    ("ucrtbase.dll", "asinhf"),
    ("ucrtbase.dll", "acoshf"),
    ("ucrtbase.dll", "atanhf"),
    ("ucrtbase.dll", "llroundl"),
    ("ucrtbase.dll", "_fdclass"),
    ("ucrtbase.dll", "_ldclass"),
    ("ucrtbase.dll", "_fdsign"),
    ("ucrtbase.dll", "_ldsign"),
    // Entry #190: cli_batch16_ext (static-web-server, nats)
    ("advapi32.dll", "CreateServiceW"),
    ("advapi32.dll", "OpenServiceW"),
    ("advapi32.dll", "DeleteService"),
    ("advapi32.dll", "ChangeServiceConfig2W"),
    ("advapi32.dll", "ControlService"),
    ("advapi32.dll", "QueryServiceStatusEx"),
    ("advapi32.dll", "RegisterServiceCtrlHandlerExW"),
    ("advapi32.dll", "SetServiceStatus"),
    ("advapi32.dll", "StartServiceCtrlDispatcherW"),
    ("pdh.dll", "PdhOpenQuery"),
    ("pdh.dll", "PdhAddCounterW"),
    ("pdh.dll", "PdhGetFormattedCounterArrayW"),
    ("ncrypt.dll", "NCryptSignHash"),
    // Entry #193: cli_batch17_ext (side-by-side companion DLLs + Batch 17)
    ("ucrtbase.dll", "_stat64i32"),
    ("ucrtbase.dll", "_wsopen_s"),
    ("ucrtbase.dll", "abs"),
    ("kernel32.dll", "WTSGetActiveConsoleSessionId"),
    ("advapi32.dll", "CreateProcessAsUserW"),
    ("wtsapi32.dll", "WTSQueryUserToken"),
    // Entry #195: cli_batch18_ext (CLI Batch 18 -> 200+ live Linux tools)
    ("psapi.dll", "EnumProcessModules"),
    ("user32.dll", "FindWindowW"),
    ("ucrtbase.dll", "__stdio_common_vfwprintf"),
    // Entry #197: cli_batch19_ext (CLI Batch 19 -> 240+ live Linux tools)
    ("advapi32.dll", "RegSetKeyValueW"),
    // Entry #201: cli_batch20_ext (CLI Batch 20 -> 275+ live Linux tools)
    ("kernel32.dll", "lstrcmpA"),
    ("kernel32.dll", "GetConsoleScreenBufferInfoEx"),
    ("kernel32.dll", "OpenJobObjectW"),
    ("ntdll.dll", "NtOpenProcess"),
    ("netapi32.dll", "NetLocalGroupEnum"),
    ("iphlpapi.dll", "GetIpForwardTable2"),
    ("iphlpapi.dll", "GetExtendedTcpTable"),
    ("iphlpapi.dll", "GetExtendedUdpTable"),
    ("advapi32.dll", "CryptImportKey"),
    // Entry #203: oleaut32_com (BSTR, SAFEARRAY, VARIANT, Date/Time, ErrorInfo)
    ("oleaut32.dll", "SysAllocStringByteLen"),
    ("oleaut32.dll", "SysReAllocString"),
    ("oleaut32.dll", "SysReAllocStringLen"),
    ("oleaut32.dll", "SysStringByteLen"),
    ("oleaut32.dll", "SafeArrayCreate"),
    ("oleaut32.dll", "SafeArrayCreateEx"),
    ("oleaut32.dll", "SafeArrayCopy"),
    ("oleaut32.dll", "SafeArrayGetDim"),
    ("oleaut32.dll", "SafeArrayGetElemsize"),
    ("oleaut32.dll", "SafeArrayGetLBound"),
    ("oleaut32.dll", "SafeArrayGetUBound"),
    ("oleaut32.dll", "SafeArrayLock"),
    ("oleaut32.dll", "SafeArrayUnlock"),
    ("oleaut32.dll", "SafeArrayAccessData"),
    ("oleaut32.dll", "SafeArrayUnaccessData"),
    ("oleaut32.dll", "SafeArrayGetElement"),
    ("oleaut32.dll", "SafeArrayRedim"),
    ("oleaut32.dll", "SafeArrayGetVartype"),
    ("oleaut32.dll", "VariantCopy"),
    ("oleaut32.dll", "VariantCopyInd"),
    ("oleaut32.dll", "VariantChangeType"),
    ("oleaut32.dll", "VariantChangeTypeEx"),
    ("oleaut32.dll", "VariantCompare"),
    ("oleaut32.dll", "SystemTimeToVariantTime"),
    ("oleaut32.dll", "VariantTimeToSystemTime"),
    ("oleaut32.dll", "DosDateTimeToVariantTime"),
    ("oleaut32.dll", "VariantTimeToDosDateTime"),
    ("oleaut32.dll", "CreateErrorInfo"),
    // Entry #215: cli_batch21_ext (CLI Batch 21 -> 350+ live Linux tools)
    ("ntdll.dll", "LdrFindEntryForAddress"),
    ("ntdll.dll", "LdrRegisterDllNotification"),
    ("kernel32.dll", "QueryFullProcessImageNameA"),
    ("kernel32.dll", "ProcessIdToSessionId"),
    ("ucrtbase.dll", "_wunlink"),
    ("ucrtbase.dll", "wcschr"),
    ("ucrtbase.dll", "_wutime64"),
    ("ucrtbase.dll", "_wrename"),
    // Entry #226: cli_batch22_ext (CLI Batch 22 -> 500+ live Linux tools)
    ("ntdll.dll", "RtlInitUnicodeString"),
    ("ntdll.dll", "NtCreateKeyedEvent"),
    ("ntdll.dll", "NtWaitForKeyedEvent"),
    ("ucrtbase.dll", "wcscat"),
    ("ucrtbase.dll", "iswspace"),
    ("ucrtbase.dll", "_invalid_parameter_noinfo_noreturn"),
    ("kernel32.dll", "GetCurrentConsoleFont"),
    ("kernel32.dll", "SystemTimeToTzSpecificLocalTimeEx"),
    ("kernel32.dll", "TzSpecificLocalTimeToSystemTimeEx"),
    ("kernel32.dll", "GetSystemFirmwareTable"),
    ("kernel32.dll", "GetComputerNameExA"),
    ("advapi32.dll", "IsValidAcl"),
    ("advapi32.dll", "GetUserNameA"),
    ("combase.dll", "RoOriginateErrorW"),
    ("iphlpapi.dll", "GetIpForwardTable"),
    ("user32.dll", "IsDialogMessageW"),
    // Entry #239: cli_batch23_ext (CLI Batch 23 -> 650+ live Linux tools)
    ("ucrtbase.dll", "llabs"),
    ("ucrtbase.dll", "qsort_s"),
    ("ucrtbase.dll", "_rotl"),
    ("ucrtbase.dll", "_rotr"),
    ("ucrtbase.dll", "_byteswap_uint64"),
    ("ucrtbase.dll", "_wcsdup"),
    ("ucrtbase.dll", "_ftime64"),
    ("ucrtbase.dll", "_invoke_watson"),
    ("ucrtbase.dll", "_dtest"),
    ("advapi32.dll", "SetNamedSecurityInfoW"),
    (
        "advapi32.dll",
        "ConvertSecurityDescriptorToStringSecurityDescriptorW",
    ),
    ("kernel32.dll", "GetApplicationUserModelId"),
    ("kernel32.dll", "GetPackageFullName"),
    ("kernel32.dll", "GetPackageFamilyName"),
    ("shlwapi.dll", "SHCreateStreamOnFileW"),
    ("gdi32.dll", "GetObjectA"),
    ("user32.dll", "DrawTextA"),
    // Entry #243: cli_batch24_ext (CLI Batch 24 -> 1,000+ live Linux tools)
    ("ucrtbase.dll", "iswalnum"),
    ("ucrtbase.dll", "iswalpha"),
    ("ucrtbase.dll", "iswblank"),
    ("ucrtbase.dll", "iswdigit"),
    ("ucrtbase.dll", "iswlower"),
    ("ucrtbase.dll", "iswpunct"),
    ("ucrtbase.dll", "iswupper"),
    ("ucrtbase.dll", "iswxdigit"),
    ("ucrtbase.dll", "_isctype"),
    ("ucrtbase.dll", "wcsncpy"),
    ("ucrtbase.dll", "atoll"),
    ("ucrtbase.dll", "wcstod"),
    ("ucrtbase.dll", "wcstof"),
    ("ucrtbase.dll", "wcstoll"),
    ("ucrtbase.dll", "wcstoull"),
    ("ucrtbase.dll", "_ultow_s"),
    ("ucrtbase.dll", "lrintf"),
    ("ucrtbase.dll", "_get_timezone"),
    ("ucrtbase.dll", "_putenv_s"),
    ("ucrtbase.dll", "_getcwd"),
    ("ucrtbase.dll", "fputws"),
    ("ucrtbase.dll", "_vsnwprintf"),
    ("ucrtbase.dll", "__stdio_common_vswprintf_s"),
    ("ucrtbase.dll", "__intrinsic_setjmpex"),
    (
        "msvcp140.dll",
        "?_Raise_handler@std@@3P6AXAEBVexception@stdext@@@ZEA",
    ),
    ("kernel32.dll", "GetSystemWindowsDirectoryW"),
    ("kernel32.dll", "IsWow64Process2"),
    ("kernel32.dll", "CreateEventExW"),
    ("kernel32.dll", "GetProcessMitigationPolicy"),
    ("kernel32.dll", "OpenFileById"),
    ("ntdll.dll", "NtYieldExecution"),
    ("ntdll.dll", "NtQueryInformationByName"),
    ("user32.dll", "GetShellWindow"),
    ("user32.dll", "SetMenuDefaultItem"),
    ("user32.dll", "RegisterHotKey"),
    ("user32.dll", "UnregisterHotKey"),
    ("user32.dll", "GetAncestor"),
    ("user32.dll", "IsWindowEnabled"),
    ("advapi32.dll", "SetEntriesInAclW"),
    ("advapi32.dll", "ImpersonateNamedPipeClient"),
    ("advapi32.dll", "SetThreadToken"),
    ("iphlpapi.dll", "SendARP"),
    ("shell32.dll", "SHOpenFolderAndSelectItems"),
    ("shell32.dll", "SHAppBarMessage"),
    // Entry #227: comctl_comdlg_imm_ext (M13 Desktop GUI Controls, Common Dialogs, IME & Clipboard)
    ("comctl32.dll", "InitCommonControls"),
    ("comctl32.dll", "InitCommonControlsEx"),
    ("comctl32.dll", "SetWindowSubclass"),
    ("comctl32.dll", "GetWindowSubclass"),
    ("comctl32.dll", "RemoveWindowSubclass"),
    ("comctl32.dll", "DefSubclassProc"),
    ("comctl32.dll", "ImageList_Create"),
    ("comctl32.dll", "ImageList_Destroy"),
    ("comctl32.dll", "ImageList_GetImageCount"),
    ("comctl32.dll", "ImageList_SetImageCount"),
    ("comctl32.dll", "ImageList_GetIconSize"),
    ("comctl32.dll", "ImageList_SetIconSize"),
    ("comctl32.dll", "ImageList_Add"),
    ("comctl32.dll", "ImageList_AddMasked"),
    ("comctl32.dll", "ImageList_ReplaceIcon"),
    ("comctl32.dll", "ImageList_Remove"),
    ("comctl32.dll", "ImageList_SetBkColor"),
    ("comctl32.dll", "ImageList_GetBkColor"),
    ("comctl32.dll", "TaskDialog"),
    ("comctl32.dll", "TaskDialogIndirect"),
    ("comctl32.dll", "LoadIconMetric"),
    ("comctl32.dll", "LoadIconWithScaleDown"),
    ("comctl32.dll", "DrawShadowText"),
    ("comctl32.dll", "DllGetVersion"),
    ("comctl32.dll", "_TrackMouseEvent"),
    ("comdlg32.dll", "GetOpenFileNameW"),
    ("comdlg32.dll", "GetSaveFileNameW"),
    ("comdlg32.dll", "ChooseColorA"),
    ("comdlg32.dll", "ChooseColorW"),
    ("comdlg32.dll", "ChooseFontA"),
    ("comdlg32.dll", "ChooseFontW"),
    ("comdlg32.dll", "FindTextA"),
    ("comdlg32.dll", "FindTextW"),
    ("comdlg32.dll", "ReplaceTextA"),
    ("comdlg32.dll", "ReplaceTextW"),
    ("comdlg32.dll", "PrintDlgA"),
    ("comdlg32.dll", "PrintDlgW"),
    ("comdlg32.dll", "PrintDlgExW"),
    ("comdlg32.dll", "PageSetupDlgW"),
    ("comdlg32.dll", "CommDlgExtendedError"),
    ("imm32.dll", "ImmCreateContext"),
    ("imm32.dll", "ImmDestroyContext"),
    ("imm32.dll", "ImmGetOpenStatus"),
    ("imm32.dll", "ImmSetOpenStatus"),
    ("imm32.dll", "ImmGetConversionStatus"),
    ("imm32.dll", "ImmSetConversionStatus"),
    ("imm32.dll", "ImmGetCompositionWindow"),
    ("imm32.dll", "ImmGetCandidateWindow"),
    ("imm32.dll", "ImmGetCompositionStringA"),
    ("imm32.dll", "ImmGetDefaultIMEWnd"),
    ("imm32.dll", "ImmIsIME"),
    ("user32.dll", "GetClipboardOwner"),
    ("user32.dll", "GetOpenClipboardWindow"),
    ("user32.dll", "GetClipboardFormatNameW"),
    ("user32.dll", "CountClipboardFormats"),
    ("user32.dll", "GetPriorityClipboardFormat"),
    ("user32.dll", "AddClipboardFormatListener"),
    ("user32.dll", "RemoveClipboardFormatListener"),
    // Entry #229: gui_apps_ext (M12/M13 permissive Win64 desktop GUI bring-up)
    ("ntdll.dll", "RtlVerifyVersionInfo"),
    ("kernel32.dll", "PeekConsoleInputA"),
    ("kernel32.dll", "DebugBreakProcess"),
    ("kernel32.dll", "WinExec"),
    ("kernel32.dll", "lstrcatW"),
    ("user32.dll", "CreateIcon"),
    ("user32.dll", "InvalidateRect"),
    ("user32.dll", "IsRectEmpty"),
    ("user32.dll", "AdjustWindowRectExForDpi"),
    ("user32.dll", "EnableNonClientDpiScaling"),
    ("dwmapi.dll", "DwmGetCompositionTimingInfo"),
    ("gdi32.dll", "CreateFontW"),
    ("gdi32.dll", "CreatePen"),
    ("gdi32.dll", "Rectangle"),
    ("gdi32.dll", "ExtTextOutW"),
    ("msvcrt.dll", "_itoa"),
    ("msvcrt.dll", "_ltoa"),
    ("msvcrt.dll", "_i64toa"),
    ("msvcrt.dll", "_ultoa"),
    ("msvcrt.dll", "_ui64toa"),
    ("msvcrt.dll", "_strrev"),
    ("msvcrt.dll", "_wcsrev"),
    ("ucrtbase.dll", "_wcsrev"),
    ("msvcrt.dll", "_pipe"),
    ("ucrtbase.dll", "_pipe"),
    ("msvcrt.dll", "difftime"),
    ("msvcrt.dll", "wcsstr"),
    ("msvcrt.dll", "_wfullpath"),
    ("msvcrt.dll", "_wstat"),
    ("msvcrt.dll", "_chdir"),
    ("msvcrt.dll", "_findfirst64"),
    ("msvcrt.dll", "_findnext64"),
    ("msvcrt.dll", "sprintf"),
    ("msvcrt.dll", "_snwprintf"),
    ("msvcrt.dll", "fscanf"),
    ("setupapi.dll", "SetupDiGetDeviceInterfaceDetailA"),
    ("setupapi.dll", "SetupDiGetDeviceRegistryPropertyA"),
    ("winmm.dll", "waveOutGetNumDevs"),
    ("winmm.dll", "waveInGetNumDevs"),
    ("winmm.dll", "waveOutGetDevCapsA"),
    ("winmm.dll", "waveOutGetDevCapsW"),
    ("winmm.dll", "waveInGetDevCapsA"),
    ("winmm.dll", "waveInGetDevCapsW"),
    ("winmm.dll", "waveOutGetErrorTextW"),
    ("winmm.dll", "waveOutOpen"),
    ("winmm.dll", "waveInOpen"),
    ("winmm.dll", "waveOutClose"),
    ("winmm.dll", "waveOutPrepareHeader"),
    ("winmm.dll", "waveOutUnprepareHeader"),
    ("winmm.dll", "waveOutReset"),
    ("winmm.dll", "waveOutWrite"),
    ("winmm.dll", "waveInClose"),
    ("winmm.dll", "waveInPrepareHeader"),
    ("winmm.dll", "waveInUnprepareHeader"),
    ("winmm.dll", "waveInReset"),
    ("winmm.dll", "waveInStart"),
    ("winmm.dll", "waveInAddBuffer"),
    // Entry #237: permissive Win64 terminal/GUI imports (WezTerm MIT)
    ("winhttp.dll", "WinHttpSetCredentials"),
    ("winhttp.dll", "WinHttpQueryAuthSchemes"),
    ("winhttp.dll", "WinHttpSetStatusCallback"),
    ("rpcrt4.dll", "UuidCreate"),
    ("kernel32.dll", "GetCommModemStatus"),
    ("kernel32.dll", "SetCommTimeouts"),
    ("kernel32.dll", "SetCommState"),
    ("kernel32.dll", "GetCommState"),
    ("kernel32.dll", "SetDefaultDllDirectories"),
    ("user32.dll", "SetKeyboardState"),
    ("gdi32.dll", "GetFontData"),
    ("uxtheme.dll", "GetThemeFont"),
    ("uxtheme.dll", "GetThemeSysFont"),
    // Entry #245: Lapce (Apache-2.0) user32 menu/accelerator/icon/DC/coord exports
    ("user32.dll", "CreateMenu"),
    ("user32.dll", "AppendMenuW"),
    ("user32.dll", "SetMenu"),
    ("user32.dll", "DrawMenuBar"),
    ("user32.dll", "GetMenuBarInfo"),
    ("user32.dll", "CreateAcceleratorTableW"),
    ("user32.dll", "DestroyAcceleratorTable"),
    ("user32.dll", "DrawIconEx"),
    ("user32.dll", "GetWindowDC"),
    ("user32.dll", "MapWindowPoints"),
    // Entry #256: M12 MSVCP140 C++11/17 runtime & permissive GUI app exports
    ("cfgmgr32.dll", "CM_Get_Device_IDW"),
    ("cfgmgr32.dll", "CM_Get_DevNode_Registry_PropertyW"),
    ("kernel32.dll", "SetFileValidData"),
    ("kernel32.dll", "GetNumaHighestNodeNumber"),
    ("kernel32.dll", "GetNumaNodeProcessorMaskEx"),
    ("kernel32.dll", "OpenFileMappingA"),
    ("shell32.dll", "IsUserAnAdmin"),
    ("ucrtbase.dll", "_get_stream_buffer_pointers"),
    ("msvcp140.dll", "_Mtx_init_in_situ"),
    ("msvcp140.dll", "_Mtx_destroy_in_situ"),
    ("msvcp140.dll", "_Mtx_lock"),
    ("msvcp140.dll", "_Mtx_trylock"),
    ("msvcp140.dll", "_Mtx_unlock"),
    ("msvcp140.dll", "_Mtx_current_owns"),
    ("msvcp140.dll", "_Cnd_init_in_situ"),
    ("msvcp140.dll", "_Cnd_destroy_in_situ"),
    ("msvcp140.dll", "_Cnd_wait"),
    ("msvcp140.dll", "_Cnd_timedwait"),
    ("msvcp140.dll", "_Cnd_signal"),
    ("msvcp140.dll", "_Cnd_broadcast"),
    ("msvcp140.dll", "_Cnd_register_at_thread_exit"),
    ("msvcp140.dll", "_Cnd_unregister_at_thread_exit"),
    ("msvcp140.dll", "_Cnd_do_broadcast_at_thread_exit"),
    ("msvcp140.dll", "_Thrd_hardware_concurrency"),
    ("msvcp140.dll", "_Thrd_id"),
    ("msvcp140.dll", "_Thrd_join"),
    ("msvcp140.dll", "_Thrd_detach"),
    ("msvcp140.dll", "_Thrd_yield"),
    ("msvcp140.dll", "_Thrd_sleep"),
    ("msvcp140.dll", "_Xtime_get_ticks"),
    ("msvcp140.dll", "_Query_perf_counter"),
    ("msvcp140.dll", "_Query_perf_frequency"),
    ("msvcp140.dll", "?_Xbad_alloc@std@@YAXXZ"),
    ("msvcp140.dll", "?_Xbad_function_call@std@@YAXXZ"),
    ("msvcp140.dll", "?_Throw_Cpp_error@std@@YAXH@Z"),
    ("msvcp140.dll", "?_Throw_C_error@std@@YAXH@Z"),
    ("msvcp140.dll", "?_Syserror_map@std@@YAPEBDH@Z"),
    ("msvcp140.dll", "?_Winerror_map@std@@YAHH@Z"),
    ("msvcp140.dll", "?uncaught_exception@std@@YA_NXZ"),
    ("msvcp140.dll", "?uncaught_exceptions@std@@YAHXZ"),
    ("msvcp140.dll", "?_Random_device@std@@YAIXZ"),
    ("msvcp140.dll", "??0_Lockit@std@@QEAA@H@Z"),
    ("msvcp140.dll", "??1_Lockit@std@@QEAA@XZ"),
    ("msvcp140.dll", "?_Id_cnt@id@locale@std@@0HA"),
    (
        "msvcp140.dll",
        "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A",
    ),
    ("msvcp140.dll", "?id@?$numpunct@D@std@@2V0locale@2@A"),
    ("msvcp140.dll", "?id@?$numpunct@_W@std@@2V0locale@2@A"),
    (
        "msvcp140.dll",
        "??_8?$basic_ostream@DU?$char_traits@D@std@@@std@@7B@",
    ),
    (
        "msvcp140.dll",
        "?_Getgloballocale@locale@std@@CAPEAV_Locimp@12@XZ",
    ),
    ("msvcp140.dll", "?classic@locale@std@@SAAEBV12@XZ"),
    (
        "msvcp140.dll",
        "?always_noconv@codecvt_base@std@@QEBA_NXZ",
    ),
    (
        "msvcp140.dll",
        "?in@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z",
    ),
    (
        "msvcp140.dll",
        "?out@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z",
    ),
    (
        "msvcp140.dll",
        "?unshift@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
    ),
    (
        "msvcp140.dll",
        "?_Getcat@?$codecvt@DDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
    ),
    (
        "msvcp140.dll",
        "??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@XZ",
    ),
    (
        "msvcp140.dll",
        "??1?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    ),
    (
        "msvcp140.dll",
        "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXXZ",
    ),
    (
        "msvcp140.dll",
        "?_Lock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ",
    ),
    (
        "msvcp140.dll",
        "?_Unlock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ",
    ),
    (
        "msvcp140.dll",
        "?getloc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEBA?AVlocale@2@XZ",
    ),
    (
        "msvcp140.dll",
        "?imbue@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAXAEBVlocale@2@@Z",
    ),
    (
        "msvcp140.dll",
        "?sync@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
    ),
    (
        "msvcp140.dll",
        "?setbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAPEAV12@PEAD_J@Z",
    ),
    (
        "msvcp140.dll",
        "?showmanyc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JXZ",
    ),
    (
        "msvcp140.dll",
        "?uflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
    ),
    (
        "msvcp140.dll",
        "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z",
    ),
    (
        "msvcp140.dll",
        "?xsputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEBD_J@Z",
    ),
    (
        "msvcp140.dll",
        "?sputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA_JPEBD_J@Z",
    ),
    (
        "msvcp140.dll",
        "?sputc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHD@Z",
    ),
    (
        "msvcp140.dll",
        "??0?$basic_ios@DU?$char_traits@D@std@@@std@@IEAA@XZ",
    ),
    (
        "msvcp140.dll",
        "??1?$basic_ios@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    ),
    (
        "msvcp140.dll",
        "?clear@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z",
    ),
    (
        "msvcp140.dll",
        "?setstate@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z",
    ),
    (
        "msvcp140.dll",
        "?imbue@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z",
    ),
    (
        "msvcp140.dll",
        "??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z",
    ),
    (
        "msvcp140.dll",
        "??1?$basic_ostream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    ),
    (
        "msvcp140.dll",
        "?flush@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ",
    ),
    (
        "msvcp140.dll",
        "?_Osfx@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@I@Z",
    ),
    (
        "msvcp140.dll",
        "??0?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z",
    ),
    (
        "msvcp140.dll",
        "??1?$basic_istream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    ),
    (
        "msvcp140.dll",
        "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z",
    ),
    (
        "msvcp140.dll",
        "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
    ),
    (
        "msvcp140.dll",
        "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
    ),
    (
        "msvcp140.dll",
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAN@Z",
    ),
    (
        "msvcp140.dll",
        "??0?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z",
    ),
    (
        "msvcp140.dll",
        "??1?$basic_iostream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    ),
    ("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z"),
    // Entry #257: gui_apps_batch2 (M12 20+ live Win64 desktop GUI apps on Linux)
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
    ("iphlpapi.dll", "NotifyUnicastIpAddressChange"),
    ("iphlpapi.dll", "NotifyRouteChange2"),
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
    ("msimg32.dll", "AlphaBlend"),
    ("mmdevapi.dll", "ActivateAudioInterfaceAsync"),
    ("d3d11.dll", "D3D11CreateDevice"),
    ("d3d11.dll", "D3D11CreateDeviceAndSwapChain"),
    ("wintrust.dll", "CryptCATAdminCalcHashFromFileHandle2"),
    ("winspool.drv.dll", "OpenPrinterW"),
    ("winspool.drv.dll", "ClosePrinter"),
    ("winspool.drv.dll", "GetDefaultPrinterW"),
    ("winspool.drv.dll", "EnumPrintersW"),
    ("winspool.drv.dll", "DocumentPropertiesW"),
    ("winspool.drv.dll", "FindFirstPrinterChangeNotification"),
    ("winspool.drv.dll", "FindNextPrinterChangeNotification"),
    ("winspool.drv.dll", "FindClosePrinterChangeNotification"),
    ("winspool.drv.dll", "FreePrinterNotifyInfo"),
    ("winspool.drv.dll", "GetJobW"),
    ("prntvpt.dll", "PTOpenProvider"),
    ("prntvpt.dll", "PTCloseProvider"),
    ("prntvpt.dll", "PTGetPrintCapabilities"),
    ("prntvpt.dll", "PTConvertDevModeToPrintTicket"),
    ("prntvpt.dll", "PTConvertPrintTicketToDevMode"),
    ("prntvpt.dll", "PTMergeAndValidatePrintTicket"),
    ("prntvpt.dll", "PTReleaseMemory"),
    ("windows.data.pdf.dll", "PdfCreateRenderer"),
    ("shcore.dll", "CreateRandomAccessStreamOnFile"),
    ("shcore.dll", "CreateStreamOverRandomAccessStream"),
    // Entry #259: gui_apps_batch3 (M12 25+ live Win64 desktop GUI apps on Linux)
    ("ucrtbase.dll", "_lrotl"),
    ("ucrtbase.dll", "_get_narrow_winmain_command_line"),
    ("ucrtbase.dll", "wcsrtombs"),
    ("vcruntime140.dll", "_set_purecall_handler"),
    ("psapi.dll", "GetModuleInformation"),
    ("user32.dll", "GetPointerPenInfoHistory"),
    ("user32.dll", "SkipPointerFrameMessages"),
    ("user32.dll", "CopyImage"),
    ("user32.dll", "SetPropA"),
    ("user32.dll", "GetPropA"),
    ("kernel32.dll", "GetDriveTypeA"),
    ("kernel32.dll", "GetLogicalDriveStringsA"),
    ("msvcp140.dll", "??0ios_base@std@@IEAA@XZ"),
    ("msvcp140.dll", "??1ios_base@std@@UEAA@XZ"),
    ("msvcp140.dll", "?fail@ios_base@std@@QEBA_NXZ"),
    (
        "msvcp140.dll",
        "?init@?$basic_ios@DU?$char_traits@D@std@@@std@@IEAAXPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@_N@Z",
    ),
    (
        "msvcp140.dll",
        "?_Ipfx@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_N_N@Z",
    ),
    (
        "msvcp140.dll",
        "?sbumpc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
    ),
    (
        "msvcp140.dll",
        "?sgetc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
    ),
    (
        "msvcp140.dll",
        "?snextc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
    ),
    // Entry #262: gui_apps_batch4 (M12 cross 30+ live Win64 desktop GUI apps on Linux)
    ("crypt32.dll", "CryptProtectMemory"),
    ("crypt32.dll", "CryptHashCertificate"),
    ("ucrtbase.dll", "nan"),
    ("ucrtbase.dll", "remquo"),
    ("ntdll.dll", "atan"),
    ("ntdll.dll", "ceil"),
    ("ntdll.dll", "cos"),
    ("ntdll.dll", "floor"),
    ("ntdll.dll", "pow"),
    ("ntdll.dll", "sin"),
    ("ntdll.dll", "tan"),
    ("gdi32.dll", "TextOutW"),
    ("gdi32.dll", "EnumFontFamiliesExW"),
    ("gdi32.dll", "StartDocW"),
    ("gdi32.dll", "EndDoc"),
    ("gdi32.dll", "AbortDoc"),
    ("gdi32.dll", "StartPage"),
    ("gdi32.dll", "EndPage"),
    ("kernel32.dll", "VirtualProtectEx"),
    ("kernel32.dll", "GetOverlappedResultEx"),
    ("user32.dll", "GetCurrentInputMessageSource"),
    ("user32.dll", "SetClassLongPtrW"),
    ("cfgmgr32.dll", "CM_Locate_DevNodeW"),
    ("cfgmgr32.dll", "CM_Get_Device_Interface_List_SizeW"),
    ("cfgmgr32.dll", "CM_Get_Device_Interface_ListW"),
    ("cfgmgr32.dll", "CM_Get_Device_Interface_PropertyW"),
    ("cfgmgr32.dll", "CM_Get_DevNode_PropertyW"),
    // Entry #264: gui_apps_batch5 (M12 40+ live Win64 desktop GUI apps on Linux)
    ("ole32.dll", "DoDragDrop"),
    ("shell32.dll", "ILCreateFromPathW"),
    ("shell32.dll", "SHCreateShellItemArrayFromIDLists"),
    ("mfreadwrite.dll", "MFCreateSourceReaderFromMediaSource"),
    ("mf.dll", "MFEnumDeviceSources"),
    ("user32.dll", "IsChild"),
    ("gdi32.dll", "CreateRectRgnIndirect"),
    ("shell32.dll", "SHCreateShellItemArrayFromDataObject"),
    // Entry #268: gui_apps_batch6 (M12 50+ live Win64 desktop GUI apps on Linux)
    ("cfgmgr32.dll", "CM_MapCrToWin32Err"),
    ("cfgmgr32.dll", "CM_Register_Notification"),
    ("cfgmgr32.dll", "CM_Unregister_Notification"),
    ("cfgmgr32.dll", "CM_Get_Sibling"),
    ("cfgmgr32.dll", "CM_Get_Child"),
    ("cfgmgr32.dll", "CM_Open_DevNode_Key"),
    ("kernel32.dll", "PathCchStripPrefix"),
    ("kernel32.dll", "TrySubmitThreadpoolCallback"),
    ("kernel32.dll", "CreateThreadpoolIo"),
    ("kernel32.dll", "StartThreadpoolIo"),
    ("kernel32.dll", "CancelThreadpoolIo"),
    ("kernel32.dll", "CloseThreadpoolIo"),
    ("kernel32.dll", "EscapeCommFunction"),
    ("kernel32.dll", "SetCommBreak"),
    ("kernel32.dll", "ClearCommBreak"),
    ("kernel32.dll", "PurgeComm"),
    ("kernel32.dll", "ClearCommError"),
    ("winspool.drv.dll", "GetPrinterDriverW"),
    ("winspool.drv.dll", "GetPrinterW"),
    ("user32.dll", "FindWindowExW"),
    ("user32.dll", "ShowWindowAsync"),
    ("user32.dll", "RegisterSuspendResumeNotification"),
    ("user32.dll", "UnregisterSuspendResumeNotification"),
    ("user32.dll", "GetKeyboardLayoutNameW"),
    ("gdi32.dll", "AddFontResourceW"),
    ("gdi32.dll", "RemoveFontResourceW"),
    ("gdi32.dll", "GetEnhMetaFileBits"),
    ("shell32.dll", "SHGetDesktopFolder"),
    ("icuuc.dll", "u_strlen"),
    ("ole32.dll", "IIDFromString"),
    ("winusb.dll", "WinUsb_Initialize"),
    ("winusb.dll", "WinUsb_Free"),
    ("winusb.dll", "WinUsb_GetAssociatedInterface"),
    ("winusb.dll", "WinUsb_SetPipePolicy"),
    ("winusb.dll", "WinUsb_ResetPipe"),
    ("winusb.dll", "WinUsb_ControlTransfer"),
    ("winusb.dll", "WinUsb_ReadPipe"),
    ("winusb.dll", "WinUsb_WritePipe"),
    // Entry #273: gui_apps_batch7 (Zed GPUI retest + M12 60+ live Win64 desktop GUI apps on Linux)
    ("mscms.dll", "WcsGetUsePerUserProfiles"),
    ("mscms.dll", "WcsGetDefaultColorProfileSize"),
    ("mscms.dll", "WcsGetDefaultColorProfile"),
    ("mscms.dll", "GetColorDirectoryW"),
    ("winmm.dll", "midiInGetDevCapsW"),
    ("winmm.dll", "midiInMessage"),
    ("winmm.dll", "midiInReset"),
    ("winmm.dll", "midiInPrepareHeader"),
    ("winmm.dll", "midiInUnprepareHeader"),
    ("winmm.dll", "midiInAddBuffer"),
    ("kernel32.dll", "Beep"),
    ("kernel32.dll", "EnumResourceLanguagesA"),
    ("kernel32.dll", "EnumSystemLocalesA"),
    ("kernel32.dll", "GetThreadLocale"),
    ("vcruntime140.dll", "__uncaught_exceptions"),
    ("vcruntime140.dll", "__RTtypeid"),
    ("vcruntime140.dll", "__RTDynamicCast"),
    ("vcruntime140.dll", "__std_type_info_name"),
    ("ucrtbase.dll", "_putenv"),
    ("ucrtbase.dll", "_access"),
    ("ucrtbase.dll", "_fstat64i32"),
    ("ucrtbase.dll", "nextafterf"),
    ("ucrtbase.dll", "modff"),
    ("ucrtbase.dll", "_isctype_l"),
    ("ucrtbase.dll", "_controlfp_s"),
    ("ucrtbase.dll", "_controlfp"),
    ("ucrtbase.dll", "_strtoi64_l"),
    ("ucrtbase.dll", "_strtoui64_l"),
    ("ucrtbase.dll", "_strtof_l"),
    ("ucrtbase.dll", "_strtold_l"),
    ("ucrtbase.dll", "___mb_cur_max_l_func"),
    ("ucrtbase.dll", "div"),
    ("gdi32.dll", "LineTo"),
    ("gdi32.dll", "MoveToEx"),
    ("gdi32.dll", "SetBrushOrgEx"),
    ("gdi32.dll", "SetStretchBltMode"),
    ("gdi32.dll", "SetICMMode"),
    ("gdi32.dll", "Ellipse"),
    ("combase.dll", "RoGetAgileReference"),
    // Entry #286: gui_apps_batch7 (M12 75+ live Win64 desktop GUI apps on Linux)
    ("shell32.dll", "SHAddToRecentDocs"),
    ("shell32.dll", "SHParseDisplayName"),
    ("shell32.dll", "GetCurrentProcessExplicitAppUserModelID"),
    ("user32.dll", "CopyIcon"),
    ("user32.dll", "SetSystemCursor"),
    ("user32.dll", "GetDpiForSystem"),
    ("user32.dll", "PrintWindow"),
    ("gdi32.dll", "GdiFlush"),
    ("gdi32.dll", "CreateDIBitmap"),
    ("gdi32.dll", "SetEnhMetaFileBits"),
    ("gdi32.dll", "DeleteEnhMetaFile"),
    ("imm32.dll", "ImmGetVirtualKey"),
    ("cfgmgr32.dll", "CM_Get_DevNode_Status"),
    ("setupapi.dll", "SetupDiOpenDevRegKey"),
    ("setupapi.dll", "SetupDiGetDeviceInstanceIdW"),
    ("setupapi.dll", "SetupDiClassGuidsFromNameW"),
    // Entry #308: PROPVARIANT/VARIANT (iced-cube), Win32/OLE/WTS/SCM (NyaTerm), MIDI/display/APC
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
    // Entry #314: WinMM MCI, Shlwapi IStream, Shell Icon, DPI/SPI, GDI RoundRect, OLE Ex, CRT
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
    ("msvcrt.dll", "_wfindfirst64"),
    ("msvcrt.dll", "_wfindnext64"),
    // Entry #315: Menu close, power suspend refusal, DXGI device manager wire-up, comm/reg ANSI
    ("user32.dll", "EndMenu"),
    ("powrprof.dll", "SetSuspendState"),
    ("mfplat.dll", "MFCreateDXGIDeviceManager"),
    ("kernel32.dll", "GetCommTimeouts"),
    ("advapi32.dll", "RegEnumValueA"),
    ("advapi32.dll", "RegQueryInfoKeyA"),
    // Entry #319: 3D/GPU/GUI unblocks (ImGuizmo, sdf-viewer, scrcpy-mask, dbx, screenit, tagcraft, darkline, dwrite-hlsl, scalaui, AlbumCraft)
    ("msvcrt.dll", "_aligned_realloc"),
    ("ucrtbase.dll", "_aligned_realloc"),
    ("user32.dll", "ChangeDisplaySettingsA"),
    ("user32.dll", "ChildWindowFromPointEx"),
    ("user32.dll", "IsWindowUnicode"),
    ("user32.dll", "CharLowerBuffW"),
    ("gdi32.dll", "CopyEnhMetaFileW"),
    ("gdi32.dll", "StretchBlt"),
    ("kernel32.dll", "CopyFileA"),
    ("dbghelp.dll", "SymFromAddrW"),
    ("dnsapi.dll", "DnsServiceResolve"),
    ("dnsapi.dll", "DnsServiceBrowse"),
    ("dnsapi.dll", "DnsServiceFreeInstance"),
    ("dnsapi.dll", "DnsServiceBrowseCancel"),
    ("dnsapi.dll", "DnsServiceResolveCancel"),
    ("ucrtbase.dll", "_resetstkoflw"),
    ("ucrtbase.dll", "_get_wide_winmain_command_line"),
    ("ucrtbase.dll", "__stdio_common_vsnwprintf_s"),
    ("ucrtbase.dll", "_wpopen"),
    ("ucrtbase.dll", "llrintf"),
    ("ucrtbase.dll", "llrint"),
    ("ucrtbase.dll", "lroundf"),
    ("ucrtbase.dll", "llroundf"),
    ("ucrtbase.dll", "llround"),
    ("ucrtbase.dll", "logbf"),
    ("ucrtbase.dll", "_fpclass"),
    ("ucrtbase.dll", "fegetround"),
    ("ucrtbase.dll", "fesetround"),
    ("ucrtbase.dll", "_clearfp"),
    ("ucrtbase.dll", "_atoi64"),
    ("ole32.dll", "CoGetMalloc"),
    ("ole32.dll", "CoRevokeClassObject"),
    ("ole32.dll", "CoReleaseServerProcess"),
    ("ole32.dll", "CoResumeClassObjects"),
    ("ole32.dll", "CoAddRefServerProcess"),
    ("shell32.dll", "SHCreateItemFromIDList"),
    ("shell32.dll", "SHGetPathFromIDListEx"),
    ("shell32.dll", "SHOpenWithDialog"),
    ("shlwapi.dll", "SHCreateStreamOnFileEx"),
    ("propsys.dll", "PSGetPropertyKeyFromName"),
    ("ntdll.dll", "RtlDllShutdownInProgress"),
    ("user32.dll", "LoadStringW"),
    // Entry #328: gui_apps_batch8 (multi-DLL, 3D, and desktop GUI unblocks)
    ("msvcrt.dll", "_access"),
    ("msvcrt.dll", "_findfirst"),
    ("msvcrt.dll", "_findnext"),
    ("msvcrt.dll", "_wcstoui64"),
    ("ucrtbase.dll", "_wcstoui64"),
    ("ucrtbase.dll", "__p__pgmptr"),
    ("ucrtbase.dll", "copysignf"),
    ("ucrtbase.dll", "__stdio_common_vfscanf"),
    ("kernel32.dll", "GetCurrentApplicationUserModelId"),
    ("kernel32.dll", "GetSystemDefaultLocaleName"),
    ("kernel32.dll", "SetProcessPreferredUILanguages"),
    ("kernel32.dll", "SetThreadInformation"),
    ("kernel32.dll", "SetProcessWorkingSetSize"),
    ("kernel32.dll", "WritePrivateProfileStringW"),
    ("kernel32.dll", "IsBadReadPtr"),
    ("kernel32.dll", "WaitForThreadpoolWorkCallbacks"),
    ("kernel32.dll", "FindFirstChangeNotificationW"),
    ("kernel32.dll", "FindNextChangeNotification"),
    ("kernel32.dll", "FindCloseChangeNotification"),
    ("ole32.dll", "StringFromCLSID"),
    ("shell32.dll", "ILFindLastID"),
    ("shell32.dll", "SHBindToObject"),
    ("shell32.dll", "SHDefExtractIconW"),
    ("shell32.dll", "SHCreateShellItem"),
    ("shlwapi.dll", "PathGetArgsW"),
    ("cfgmgr32.dll", "CM_Request_Device_EjectW"),
    ("winmm.dll", "waveInStop"),
    ("iphlpapi.dll", "GetNetworkParams"),
    ("psapi.dll", "EmptyWorkingSet"),
    ("user32.dll", "GetWindowRgnBox"),
    ("user32.dll", "FrameRect"),
    ("user32.dll", "GetCursorInfo"),
    ("user32.dll", "AnimateWindow"),
    ("user32.dll", "CloseDesktop"),
    ("user32.dll", "GetThreadDesktop"),
    ("user32.dll", "OpenInputDesktop"),
    ("user32.dll", "LockWorkStation"),
    ("gdi32.dll", "GetCurrentObject"),
    ("gdi32.dll", "SetBkColor"),
    ("gdi32.dll", "ResetDCW"),
    ("gdi32.dll", "SetTextAlign"),
    ("dwmapi.dll", "DwmDefWindowProc"),
    ("d3d11.dll", "CreateDirect3D11DeviceFromDXGIDevice"),
    ("dinput8.dll", "DirectInput8Create"),
    // Entry #332: gui_apps_batch9 (desktop GUI, SDL2, PDFium, and multi-DLL unblocks)
    ("user32.dll", "SetSysColors"),
    ("gdi32.dll", "GetTextFaceW"),
    ("gdi32.dll", "SetAbortProc"),
    ("advapi32.dll", "LookupAccountNameW"),
    ("advapi32.dll", "RegisterServiceCtrlHandlerW"),
    ("userenv.dll", "ExpandEnvironmentStringsForUserW"),
    ("ucrtbase.dll", "_strlwr"),
    ("msvcrt.dll", "_strlwr"),
    ("ucrtbase.dll", "_strupr"),
    ("msvcrt.dll", "_strupr"),
    ("ucrtbase.dll", "wctype"),
    ("ucrtbase.dll", "_wsplitpath_s"),
    ("msvcrt.dll", "_wsplitpath_s"),
    ("ucrtbase.dll", "_wfreopen_s"),
    ("msvcrt.dll", "_wfreopen_s"),
    ("crypt32.dll", "CertNameToStrW"),
    ("crypt32.dll", "CryptHashCertificate2"),
    ("crypt32.dll", "CryptMemFree"),
    ("crypt32.dll", "CryptMsgClose"),
    ("crypt32.dll", "CryptMsgGetParam"),
    ("crypt32.dll", "CryptSignMessage"),
    ("crypt32.dll", "CryptVerifyDetachedMessageSignature"),
    ("crypt32.dll", "CryptVerifyTimeStampSignature"),
    ("mfplat.dll", "MFCreateDXGISurfaceBuffer"),
    (
        "msvcp140.dll",
        "?_Rethrow_future_exception@std@@YAXVexception_ptr@1@@Z",
    ),
    // Entry #336: gui_apps_batch10 (desktop GUI, GDI+, Shell32, and multi-DLL unblocks)
    ("kernel32.dll", "SetDllDirectoryW"),
    ("kernel32.dll", "GetThreadErrorMode"),
    ("gdi32.dll", "PatBlt"),
    ("user32.dll", "GetSysColorBrush"),
    ("user32.dll", "PostThreadMessageA"),
    ("ucrtbase.dll", "_statusfp"),
    ("msvcrt.dll", "_statusfp"),
    ("msvcp140.dll", "_Lock_shared_ptr_spin_lock"),
    ("msvcp140.dll", "_Unlock_shared_ptr_spin_lock"),
    ("gdiplus.dll", "GdipAlloc"),
    ("gdiplus.dll", "GdipFree"),
    ("gdiplus.dll", "GdipCreateBitmapFromScan0"),
    ("gdiplus.dll", "GdipCloneImage"),
    ("shell32.dll", "ILCombine"),
    ("shell32.dll", "#25"),
    // Entry #341: gui_apps_batch11 (desktop GUI, GDI32, Kernel32, UCRT, and multi-DLL unblocks)
    ("user32.dll", "CreateCursor"),
    ("gdi32.dll", "FillRgn"),
    ("gdi32.dll", "CreateRoundRectRgn"),
    ("gdi32.dll", "EnumFontFamiliesW"),
    ("kernel32.dll", "GetThreadPreferredUILanguages"),
    ("kernel32.dll", "SetComputerNameExW"),
    ("kernel32.dll", "GetProcessHandleCount"),
    ("kernel32.dll", "GetProcessHeaps"),
    ("kernel32.dll", "HeapSetInformation"),
    ("kernel32.dll", "GetNamedPipeClientSessionId"),
    ("kernel32.dll", "GetNamedPipeServerSessionId"),
    ("user32.dll", "GetDlgCtrlID"),
    ("user32.dll", "InternalGetWindowText"),
    ("user32.dll", "LookupIconIdFromDirectoryEx"),
    ("user32.dll", "SetWindowCompositionAttribute"),
    ("user32.dll", "SwitchToThisWindow"),
    ("user32.dll", "ShutdownBlockReasonCreate"),
    ("user32.dll", "ShutdownBlockReasonDestroy"),
    ("ucrtbase.dll", "erff"),
    ("msvcrt.dll", "erff"),
    ("shell32.dll", "SHAssocEnumHandlers"),
    ("shell32.dll", "SHGetPropertyStoreFromParsingName"),
    ("shell32.dll", "#88"),
    ("kernel32.dll", "GetActiveProcessorGroupCount"),
    ("kernel32.dll", "HeapWalk"),
    ("powrprof.dll", "PowerGetActiveScheme"),
    ("advapi32.dll", "QueryServiceStatus"),
    // Entry #346: gui_apps_batch12 (desktop GUI, D3D11 interop, Advapi32/ETW, Winsock/MSWSOCK, WLAN, IPHLPAPI, DNSAPI, HTTPAPI)
    ("d3d11.dll", "CreateDirect3D11SurfaceFromDXGISurface"),
    ("advapi32.dll", "ConvertStringSidToSidW"),
    ("advapi32.dll", "AddAccessAllowedAce"),
    ("advapi32.dll", "AddMandatoryAce"),
    ("advapi32.dll", "RegOpenCurrentUser"),
    ("advapi32.dll", "EnumDependentServicesW"),
    ("advapi32.dll", "StartTraceW"),
    ("advapi32.dll", "ControlTraceW"),
    ("advapi32.dll", "EnableTraceEx2"),
    ("advapi32.dll", "OpenTraceW"),
    ("advapi32.dll", "ProcessTrace"),
    ("advapi32.dll", "CloseTrace"),
    // Entry #558: Tracy C++20 profiler ETW ANSI & K32 PSAPI helpers
    ("advapi32.dll", "StartTraceA"),
    ("advapi32.dll", "ControlTraceA"),
    ("advapi32.dll", "OpenTraceA"),
    ("advapi32.dll", "TraceSetInformation"),
    ("advapi32.dll", "EnumerateTraceGuidsEx"),
    ("kernel32.dll", "K32EnumDeviceDrivers"),
    ("kernel32.dll", "K32GetDeviceDriverBaseNameA"),
    ("kernel32.dll", "K32GetDeviceDriverFileNameA"),
    ("kernel32.dll", "K32GetProcessImageFileNameA"),
    ("gdi32.dll", "SetViewportOrgEx"),
    ("kernel32.dll", "GlobalAddAtomW"),
    ("kernel32.dll", "GlobalDeleteAtom"),
    ("user32.dll", "GetKeyNameTextA"),
    ("user32.dll", "PrivateExtractIconsW"),
    ("mswsock.dll", "AcceptEx"),
    ("mswsock.dll", "GetAcceptExSockaddrs"),
    ("ws2_32.dll", "WSAAddressToStringW"),
    ("ws2_32.dll", "WSAStringToAddressW"),
    ("wlanapi.dll", "WlanOpenHandle"),
    ("wlanapi.dll", "WlanCloseHandle"),
    ("wlanapi.dll", "WlanEnumInterfaces"),
    ("wlanapi.dll", "WlanFreeMemory"),
    ("wlanapi.dll", "WlanGetAvailableNetworkList"),
    ("wlanapi.dll", "WlanGetNetworkBssList"),
    ("wlanapi.dll", "WlanQueryInterface"),
    ("wlanapi.dll", "WlanScan"),
    ("iphlpapi.dll", "GetIpNetTable2"),
    ("iphlpapi.dll", "SetTcpEntry"),
    ("dnsapi.dll", "DnsGetCacheDataTable"),
    ("httpapi.dll", "HttpInitialize"),
    ("httpapi.dll", "HttpQueryServiceConfiguration"),
    ("httpapi.dll", "HttpTerminate"),
    ("coremessaging.dll", "CreateDispatcherQueueController"),
    ("kernel32.dll", "IsProcessCritical"),
    ("winmm.dll", "waveOutPause"),
    ("winmm.dll", "waveOutRestart"),
    ("winmm.dll", "waveOutMessage"),
    ("comctl32.dll", "#410"),
    ("comctl32.dll", "#412"),
    ("comctl32.dll", "#413"),
    ("tdh.dll", "TdhGetEventInformation"),
    ("tdh.dll", "TdhGetPropertySize"),
    ("tdh.dll", "TdhGetProperty"),
    ("user32.dll", "ModifyMenuW"),
    ("d2d1.dll", "D2D1CreateDevice"),
    // Entry #351: gui_apps_batch13 (desktop GUI, EventLog, Wow64/Namespace/Volume, DPI/menu/scroll/caret, Comctl32 #380, UCRT, PDH, Crypt32, Cabinet, CldApi, SFC, WofUtil)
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
    // Entry #355: gui_apps_batch14 (display affinity, PSAPI, Shell32 ANSI, GDI32 D3DKMT/clip, Kernel32 package/hardlink/mitigation/actctx, Advapi32 transacted reg, KTMW32, MSI, IPHlpApi, WevtApi, WlanApi)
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
    // Entry #358: gui_apps_batch15 (Kernel32 memory/restart/dir/tid, Advapi32 token/security, SetupAPI INF store, GDI32 DC/IC/region, User32 class, Shell32, Shlwapi URL, Ole32 clipboard, PropSys, IPHlpApi LUID/IP/route, USP10, WlanApi profiles, UCRT labs, WinRT stream)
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
    ("wlanapi.dll", "WlanGetProfile"),
    ("wlanapi.dll", "WlanGetProfileList"),
    ("ucrtbase.dll", "labs"),
    (
        "api-ms-win-shcore-stream-winrt-l1-1-0.dll",
        "CreateRandomAccessStreamOverStream",
    ),
    // Entry #365: human_cpp_batch1 (PuTTY/puttygen/pterm/pageant, SciTE, LOVE, SHADERed, Tracy Profiler)
    ("advapi32.dll", "RegOpenKeyA"),
    ("advapi32.dll", "RegDeleteKeyA"),
    ("advapi32.dll", "RegEnumKeyA"),
    ("kernel32.dll", "GlobalMemoryStatus"),
    ("kernel32.dll", "SetLocalTime"),
    ("shell32.dll", "Shell_NotifyIconA"),
    ("shell32.dll", "SHGetMalloc"),
    ("gdi32.dll", "CreateFontA"),
    ("gdi32.dll", "CreateFontIndirectA"),
    ("gdi32.dll", "CreatePalette"),
    ("gdi32.dll", "SelectPalette"),
    ("gdi32.dll", "RealizePalette"),
    ("gdi32.dll", "UnrealizeObject"),
    ("gdi32.dll", "UpdateColors"),
    ("gdi32.dll", "SetPaletteEntries"),
    ("gdi32.dll", "ExtTextOutA"),
    ("gdi32.dll", "TextOutA"),
    ("gdi32.dll", "GetBkMode"),
    ("gdi32.dll", "GetTextMetricsA"),
    ("gdi32.dll", "GetOutlineTextMetricsA"),
    ("gdi32.dll", "GetCharWidth32A"),
    ("gdi32.dll", "GetCharWidth32W"),
    ("gdi32.dll", "GetCharWidthA"),
    ("gdi32.dll", "GetCharWidthW"),
    ("gdi32.dll", "GetCharABCWidthsFloatA"),
    ("gdi32.dll", "GetCharacterPlacementW"),
    ("gdi32.dll", "GetTextExtentPointA"),
    ("gdi32.dll", "GetTextExtentExPointA"),
    ("gdi32.dll", "IntersectClipRect"),
    ("gdi32.dll", "Polyline"),
    ("gdi32.dll", "Polygon"),
    ("gdi32.dll", "SetMapMode"),
    ("gdi32.dll", "DPtoLP"),
    ("gdi32.dll", "GdiTransparentBlt"),
    ("gdi32.dll", "GetNearestColor"),
    ("gdi32.dll", "TranslateCharsetInfo"),
    ("gdi32.dll", "GetBitmapBits"),
    ("user32.dll", "AppendMenuA"),
    ("user32.dll", "InsertMenuA"),
    ("user32.dll", "InsertMenuItemA"),
    ("user32.dll", "GetMenuItemInfoA"),
    ("user32.dll", "GetMenuDefaultItem"),
    ("user32.dll", "GetMenuState"),
    ("user32.dll", "CheckMenuRadioItem"),
    ("user32.dll", "CheckDlgButton"),
    ("user32.dll", "CheckRadioButton"),
    ("user32.dll", "IsDlgButtonChecked"),
    ("user32.dll", "SetDlgItemTextA"),
    ("user32.dll", "SetDlgItemTextW"),
    ("user32.dll", "GetDlgItemTextA"),
    ("user32.dll", "GetDlgItemTextW"),
    ("user32.dll", "LoadStringA"),
    ("user32.dll", "LoadMenuA"),
    ("user32.dll", "LoadMenuW"),
    ("user32.dll", "SetDlgItemInt"),
    ("user32.dll", "GetDlgItemInt"),
    ("user32.dll", "SendDlgItemMessageA"),
    ("user32.dll", "SendDlgItemMessageW"),
    ("user32.dll", "GetWindowTextA"),
    ("user32.dll", "GetWindowTextLengthA"),
    ("user32.dll", "CreateDialogParamA"),
    ("user32.dll", "CreateDialogParamW"),
    ("user32.dll", "DialogBoxParamA"),
    ("user32.dll", "DialogBoxParamW"),
    ("user32.dll", "DefDlgProcA"),
    ("user32.dll", "IsDialogMessageA"),
    ("user32.dll", "GetNextDlgTabItem"),
    ("user32.dll", "MapDialogRect"),
    ("user32.dll", "DrawEdge"),
    ("user32.dll", "DrawFocusRect"),
    ("user32.dll", "DrawFrameControl"),
    ("user32.dll", "LoadAcceleratorsA"),
    ("user32.dll", "LoadAcceleratorsW"),
    ("user32.dll", "LoadImageA"),
    ("user32.dll", "MessageBoxIndirectW"),
    ("user32.dll", "SetClassLongPtrA"),
    ("user32.dll", "SetScrollInfo"),
    ("user32.dll", "ShowCaret"),
    ("user32.dll", "TabbedTextOutA"),
    ("user32.dll", "ToAsciiEx"),
    ("user32.dll", "BeginDeferWindowPos"),
    ("user32.dll", "DeferWindowPos"),
    ("user32.dll", "EndDeferWindowPos"),
    ("user32.dll", "GetClassInfoW"),
    ("user32.dll", "WinHelpW"),
    ("uxtheme.dll", "DrawThemeBackground"),
    ("uxtheme.dll", "DrawThemeParentBackground"),
    ("uxtheme.dll", "GetThemeBackgroundContentRect"),
    ("ucrtbase.dll", "strtok_s"),
    ("ucrtbase.dll", "asctime"),
    ("ucrtbase.dll", "_ecvt_s"),
    ("ucrtbase.dll", "___lc_collate_cp_func"),
    ("ucrtbase.dll", "___lc_locale_name_func"),
    ("ucrtbase.dll", "_finite"),
    ("ucrtbase.dll", "_isnan"),
    ("ucrtbase.dll", "_mbsnbcmp"),
    ("msvcp140_atomic_wait.dll", "__std_atomic_wait_direct"),
    ("msvcp140_atomic_wait.dll", "__std_atomic_notify_one_direct"),
    ("msvcp140_atomic_wait.dll", "__std_atomic_notify_all_direct"),
    ("kernel32.dll", "CreateTimerQueue"),
    ("gdi32.dll", "CreatePatternBrush"),
    ("gdi32.dll", "ExtCreatePen"),
    ("gdi32.dll", "GdiAlphaBlend"),
    ("gdi32.dll", "GetTextExtentExPointW"),
    ("imm32.dll", "ImmEscapeW"),
    ("user32.dll", "GetUpdateRgn"),
    ("user32.dll", "InflateRect"),
    ("user32.dll", "NotifyWinEvent"),
    // Entry #369: human_cpp_batch2 (SHADERed, Tracy Profiler, LOVE, Rerun)
    ("msvcp140.dll", "??0_Locinfo@std@@QEAA@HPEBD@Z"),
    ("msvcp140.dll", "??0_Locinfo@std@@QEAA@PEBD@Z"),
    ("msvcp140.dll", "??1_Locinfo@std@@QEAA@XZ"),
    (
        "msvcp140.dll",
        "?_Getcoll@_Locinfo@std@@QEBA?AU_Collvec@@XZ",
    ),
    ("msvcp140.dll", "?_Getname@_Locinfo@std@@QEBAPEBDXZ"),
    ("msvcp140.dll", "??0facet@locale@std@@IEAA@_K@Z"),
    ("msvcp140.dll", "??1facet@locale@std@@MEAA@XZ"),
    ("msvcp140.dll", "?_Incref@facet@locale@std@@UEAAXXZ"),
    (
        "msvcp140.dll",
        "?_Decref@facet@locale@std@@UEAAPEAV_Facet_base@3@XZ",
    ),
    ("msvcp140.dll", "??Bid@locale@std@@QEAA_KXZ"),
    ("msvcp140.dll", "?_Init@locale@std@@CAPEAV_Locimp@12@_N@Z"),
    (
        "msvcp140.dll",
        "?_New_Locimp@_Locimp@locale@std@@CAPEAV123@_N@Z",
    ),
    (
        "msvcp140.dll",
        "?_Makeloc@_Locimp@locale@std@@CAPEAV123@AEBV_Locinfo@3@HPEAV123@PEBV23@@Z",
    ),
    ("msvcp140.dll", "??4?$_Yarn@D@std@@QEAAAEAV01@PEBD@Z"),
    ("msvcp140.dll", "?c_str@?$_Yarn@D@std@@QEBAPEBDXZ"),
    (
        "msvcp140.dll",
        "?_Getcat@?$ctype@D@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
    ),
    ("msvcp140.dll", "?id@?$ctype@D@std@@2V0locale@2@A"),
    ("msvcp140.dll", "?id@?$collate@D@std@@2V0locale@2@A"),
    ("msvcp140.dll", "?tolower@?$ctype@D@std@@QEBADD@Z"),
    (
        "msvcp140.dll",
        "?tolower@?$ctype@D@std@@QEBAPEBDPEADPEBD@Z",
    ),
    ("msvcp140.dll", "_Strcoll"),
    ("msvcp140.dll", "_Strxfrm"),
    ("msvcp140.dll", "__crtLCMapStringA"),
    ("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z"),
    ("msvcp140.dll", "?_Xinvalid_argument@std@@YAXPEBD@Z"),
    (
        "msvcp140.dll",
        "?_Xregex_error@std@@YAXW4error_type@regex_constants@1@@Z",
    ),
    ("msvcp140.dll", "?_Xruntime_error@std@@YAXPEBD@Z"),
    ("msvcp140.dll", "??Bios_base@std@@QEBA_NXZ"),
    ("msvcp140.dll", "?eof@ios_base@std@@QEBA_NXZ"),
    ("msvcp140.dll", "?good@ios_base@std@@QEBA_NXZ"),
    (
        "msvcp140.dll",
        "?getloc@ios_base@std@@QEBA?AVlocale@2@XZ",
    ),
    (
        "msvcp140.dll",
        "?widen@?$basic_ios@DU?$char_traits@D@std@@@std@@QEBADD@Z",
    ),
    (
        "msvcp140.dll",
        "?setprecision@std@@YA?AU?$_Smanip@_J@1@_J@Z",
    ),
    ("msvcp140.dll", "?setw@std@@YA?AU?$_Smanip@_J@1@_J@Z"),
    (
        "msvcp140.dll",
        "?cout@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A",
    ),
    (
        "msvcp140.dll",
        "?cerr@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A",
    ),
    (
        "msvcp140.dll",
        "?eback@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    ),
    (
        "msvcp140.dll",
        "?gptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    ),
    (
        "msvcp140.dll",
        "?egptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    ),
    (
        "msvcp140.dll",
        "?pbase@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    ),
    (
        "msvcp140.dll",
        "?pptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    ),
    (
        "msvcp140.dll",
        "?epptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    ),
    (
        "msvcp140.dll",
        "?_Pninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
    ),
    (
        "msvcp140.dll",
        "?overflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHH@Z",
    ),
    (
        "msvcp140.dll",
        "?pbackfail@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHH@Z",
    ),
    (
        "msvcp140.dll",
        "?underflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
    ),
    (
        "msvcp140.dll",
        "?seekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z",
    ),
    (
        "msvcp140.dll",
        "?seekpos@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA?AV?$fpos@U_Mbstatet@@@2@V32@H@Z",
    ),
    (
        "msvcp140.dll",
        "??_D?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAXXZ",
    ),
    (
        "msvcp140.dll",
        "??_D?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ",
    ),
    (
        "msvcp140.dll",
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAH@Z",
    ),
    (
        "msvcp140.dll",
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAM@Z",
    ),
    (
        "msvcp140.dll",
        "?get@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAHXZ",
    ),
    (
        "msvcp140.dll",
        "?peek@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAHXZ",
    ),
    (
        "msvcp140.dll",
        "?ignore@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@F@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@G@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@H@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_J@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_K@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_N@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@M@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@N@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEBX@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAV01@AEAV01@@Z@Z",
    ),
    (
        "msvcp140.dll",
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@P6AAEAVios_base@1@AEAV21@@Z@Z",
    ),
    (
        "msvcp140.dll",
        "?put@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@D@Z",
    ),
    (
        "msvcp140.dll",
        "?tellp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
    ),
    (
        "msvcp140.dll",
        "?write@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEBD_J@Z",
    ),
    (
        "msvcp140.dll",
        "?write@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@PEB_W_J@Z",
    ),
    ("kernel32.dll", "CreateTimerQueueTimer"),
    ("kernel32.dll", "ChangeTimerQueueTimer"),
    ("kernel32.dll", "DeleteTimerQueueTimer"),
    ("kernel32.dll", "GlobalHandle"),
    ("kernel32.dll", "lstrcpyA"),
    ("kernel32.dll", "lstrcpynA"),
    ("kernel32.dll", "SetConsoleTitleA"),
    ("kernel32.dll", "GetNumaNodeProcessorMask"),
    ("shlwapi.dll", "PathIsUNCW"),
    ("wldap32.dll", "#22"),
    ("wldap32.dll", "#26"),
    ("wldap32.dll", "#27"),
    ("wldap32.dll", "#30"),
    ("wldap32.dll", "#32"),
    ("wldap32.dll", "#33"),
    ("wldap32.dll", "#35"),
    ("wldap32.dll", "#41"),
    ("wldap32.dll", "#46"),
    ("wldap32.dll", "#50"),
    ("wldap32.dll", "#60"),
    ("wldap32.dll", "#79"),
    ("wldap32.dll", "#143"),
    ("wldap32.dll", "#200"),
    ("wldap32.dll", "#211"),
    ("wldap32.dll", "#217"),
    ("wldap32.dll", "#301"),
    (
        "msvcp140.dll",
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAI@Z",
    ),
    ("msvcp140.dll", "?_BADOFF@std@@3_JB"),
    ("kernel32.dll", "GetPrivateProfileStringW"),
    ("ucrtbase.dll", "_i64tow_s"),
    // Entry #372: human_cpp_batch3 (RenderDoc 1.47 + LOVE 11.5)
    ("kernel32.dll", "VirtualAllocEx"),
    ("kernel32.dll", "VirtualFreeEx"),
    ("kernel32.dll", "TransactNamedPipe"),
    ("user32.dll", "wsprintfA"),
    ("user32.dll", "wsprintfW"),
    ("setupapi.dll", "SetupDiGetDevicePropertyW"),
    ("vcruntime140.dll", "__vcrt_InitializeCriticalSectionEx"),
    ("ws2_32.dll", "GetAddrInfoW"),
    ("ws2_32.dll", "FreeAddrInfoW"),
    ("ucrtbase.dll", "_malloc_base"),
    ("ucrtbase.dll", "_free_base"),
    ("ucrtbase.dll", "__stdio_common_vfwprintf_s"),
    ("ucrtbase.dll", "_wfdopen"),
    ("msvcp140.dll", "_Mtx_init"),
    ("msvcp140.dll", "_Mtx_destroy"),
    ("msvcp140.dll", "_Cnd_init"),
    ("msvcp140.dll", "_Cnd_destroy"),
    ("msvcp140.dll", "_Thrd_start"),
    // Entry #387: human_cpp_batch4 (Notepad3 7.26.602.1 + Notepad4 v26.12r6496)
    ("advapi32.dll", "IsTextUnicode"),
    ("api-ms-win-core-path-l1-1-0.dll", "PathCchRemoveExtension"),
    ("comctl32.dll", "CreateMappedBitmap"),
    ("comctl32.dll", "ImageList_GetIcon"),
    ("comctl32.dll", "ImageList_Draw"),
    ("comctl32.dll", "InitMUILanguage"),
    ("comctl32.dll", "CreateStatusWindowW"),
    ("gdi32.dll", "SetDIBits"),
    ("gdi32.dll", "SelectClipRgn"),
    ("kernel32.dll", "GetSystemDefaultUILanguage"),
    ("kernel32.dll", "SetThreadUILanguage"),
    ("kernel32.dll", "lstrcmpiA"),
    ("kernel32.dll", "lstrcpyW"),
    ("kernel32.dll", "lstrcpynW"),
    ("kernel32.dll", "GetStringTypeExW"),
    ("kernel32.dll", "GetPrivateProfileSectionNamesW"),
    ("kernel32.dll", "GetPrivateProfileSectionW"),
    ("kernel32.dll", "WritePrivateProfileSectionW"),
    ("shell32.dll", "SHGetNewLinkInfoW"),
    ("shell32.dll", "SHCreateDirectoryExW"),
    ("shell32.dll", "SHGetDataFromIDListW"),
    ("shlwapi.dll", "StrCmpICA"),
    ("shlwapi.dll", "SHAutoComplete"),
    ("shlwapi.dll", "StrCmpW"),
    ("shlwapi.dll", "StrCmpIW"),
    ("shlwapi.dll", "StrCmpNA"),
    ("shlwapi.dll", "StrCmpNW"),
    ("shlwapi.dll", "StrCSpnA"),
    ("shlwapi.dll", "StrSpnW"),
    ("shlwapi.dll", "StrDupW"),
    ("shlwapi.dll", "StrCatBuffW"),
    ("shlwapi.dll", "StrTrimA"),
    ("shlwapi.dll", "StrTrimW"),
    ("shlwapi.dll", "StrToIntExW"),
    ("shlwapi.dll", "StrFormatByteSizeW"),
    ("shlwapi.dll", "StrFormatByteSizeEx"),
    ("shlwapi.dll", "StrRetToBufW"),
    ("shlwapi.dll", "UrlCreateFromPathW"),
    ("shlwapi.dll", "PathAppendW"),
    ("shlwapi.dll", "PathCommonPrefixW"),
    ("shlwapi.dll", "PathCompactPathExW"),
    ("shlwapi.dll", "PathGetDriveNumberW"),
    ("shlwapi.dll", "PathIsPrefixW"),
    ("shlwapi.dll", "PathIsRootW"),
    ("shlwapi.dll", "PathQuoteSpacesW"),
    ("shlwapi.dll", "PathUnquoteSpacesW"),
    ("shlwapi.dll", "PathRemoveExtensionW"),
    ("shlwapi.dll", "PathStripToRootW"),
    ("shlwapi.dll", "PathRelativePathToW"),
    ("shlwapi.dll", "PathUnExpandEnvStringsW"),
    ("user32.dll", "CharLowerA"),
    ("user32.dll", "CharPrevW"),
    ("user32.dll", "CharUpperBuffW"),
    ("user32.dll", "IsCharAlphaNumericA"),
    ("user32.dll", "IsCharAlphaNumericW"),
    ("user32.dll", "IsCharLowerW"),
    ("user32.dll", "IsCharUpperW"),
    ("user32.dll", "EqualRect"),
    ("user32.dll", "ChildWindowFromPoint"),
    ("user32.dll", "DrawAnimatedRects"),
    ("user32.dll", "LockSetForegroundWindow"),
    ("user32.dll", "ShowOwnedPopups"),
    ("user32.dll", "GetComboBoxInfo"),
    ("user32.dll", "GetMenuStringW"),
    ("user32.dll", "MessageBoxExW"),
    ("user32.dll", "CreateDialogIndirectParamW"),
    ("user32.dll", "wvsprintfW"),
    ("uxtheme.dll", "BeginBufferedPaint"),
    ("uxtheme.dll", "EndBufferedPaint"),
    ("uxtheme.dll", "GetBufferedPaintBits"),
    ("uxtheme.dll", "BeginBufferedAnimation"),
    ("uxtheme.dll", "EndBufferedAnimation"),
    ("uxtheme.dll", "BufferedPaintRenderAnimation"),
    ("uxtheme.dll", "BufferedPaintStopAllAnimations"),
    ("uxtheme.dll", "DrawThemeTextEx"),
    ("uxtheme.dll", "GetThemeTransitionDuration"),
    // Entry #387: 7-Zip 26.06 (64-bit C++ standalone)
    ("kernel32.dll", "DosDateTimeToFileTime"),
    ("kernel32.dll", "FileTimeToDosDateTime"),
    ("kernel32.dll", "MoveFileWithProgressW"),
    ("kernel32.dll", "SetFileApisToOEM"),
    ("msvcrt.dll", "??1type_info@@UEAA@XZ"),
    ("msvcrt.dll", "?terminate@@YAXXZ"),
    ("msvcrt.dll", "__CxxFrameHandler"),
    ("msvcrt.dll", "_CxxThrowException"),
    // Entry #390: human_cpp_batch5 (7zFM.exe 26.06, matepath.exe, minipath.exe)
    ("advapi32.dll", "LsaOpenPolicy"),
    ("advapi32.dll", "LsaClose"),
    ("advapi32.dll", "LsaAddAccountRights"),
    ("api-ms-win-core-path-l1-1-0.dll", "PathCchAddBackslash"),
    ("api-ms-win-core-path-l1-1-0.dll", "PathCchAppend"),
    ("api-ms-win-core-path-l1-1-0.dll", "PathCchCanonicalize"),
    ("api-ms-win-core-path-l1-1-0.dll", "PathCchRenameExtension"),
    ("comctl32.dll", "CreateToolbarEx"),
    ("comctl32.dll", "PropertySheetW"),
    ("gdi32.dll", "GetClipRgn"),
    ("gdi32.dll", "EnumFontsW"),
    ("kernel32.dll", "GetUserDefaultLangID"),
    ("kernel32.dll", "lstrcmpiW"),
    ("kernel32.dll", "SetThreadPreferredUILanguages"),
    ("shell32.dll", "SHGetSpecialFolderLocation"),
    ("shell32.dll", "SHGetKnownFolderIDList"),
    ("shlwapi.dll", "PathIsSameRootW"),
    ("shlwapi.dll", "StrCpyNW"),
    ("user32.dll", "LoadBitmapW"),
    ("user32.dll", "DdeInitializeW"),
    ("user32.dll", "DdeUninitialize"),
    ("user32.dll", "DdeCreateStringHandleW"),
    ("user32.dll", "DdeFreeStringHandle"),
    ("user32.dll", "DdeConnect"),
    ("user32.dll", "DdeDisconnect"),
    ("user32.dll", "DdeClientTransaction"),
    // Entry #394: Sokol C / Tracy Update Wave 6 exports.
    ("user32.dll", "GetCursor"),
    ("dbghelp.dll", "SymLoadModuleEx"),
    ("dbghelp.dll", "SymUnloadModule64"),
    ("msvcp140.dll", "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAPEAD0PEAH001@Z"),
    // Entry #479: Pure-Rust gdiplus.dll vector graphics & composition exports.
    ("gdiplus.dll", "GdipCreateFromHDC"),
    ("gdiplus.dll", "GdipDeleteGraphics"),
    ("gdiplus.dll", "GdipFlush"),
    ("gdiplus.dll", "GdipGraphicsClear"),
    ("gdiplus.dll", "GdipSetSmoothingMode"),
    ("gdiplus.dll", "GdipGetSmoothingMode"),
    ("gdiplus.dll", "GdipSetCompositingMode"),
    ("gdiplus.dll", "GdipGetCompositingMode"),
    ("gdiplus.dll", "GdipSetTextRenderingHint"),
    ("gdiplus.dll", "GdipGetTextRenderingHint"),
    ("gdiplus.dll", "GdipSetInterpolationMode"),
    ("gdiplus.dll", "GdipSetPixelOffsetMode"),
    ("gdiplus.dll", "GdipSaveGraphics"),
    ("gdiplus.dll", "GdipRestoreGraphics"),
    ("gdiplus.dll", "GdipSetClipRect"),
    ("gdiplus.dll", "GdipSetClipRectI"),
    ("gdiplus.dll", "GdipResetClip"),
    ("gdiplus.dll", "GdipResetWorldTransform"),
    ("gdiplus.dll", "GdipTranslateWorldTransform"),
    ("gdiplus.dll", "GdipRotateWorldTransform"),
    ("gdiplus.dll", "GdipScaleWorldTransform"),
    ("gdiplus.dll", "GdipSetWorldTransform"),
    ("gdiplus.dll", "GdipGetWorldTransform"),
    ("gdiplus.dll", "GdipCreateMatrix"),
    ("gdiplus.dll", "GdipCreateMatrix2"),
    ("gdiplus.dll", "GdipDeleteMatrix"),
    ("gdiplus.dll", "GdipTranslateMatrix"),
    ("gdiplus.dll", "GdipRotateMatrix"),
    ("gdiplus.dll", "GdipScaleMatrix"),
    ("gdiplus.dll", "GdipMultiplyMatrix"),
    ("gdiplus.dll", "GdipSetMatrixElements"),
    ("gdiplus.dll", "GdipGetMatrixElements"),
    ("gdiplus.dll", "GdipInvertMatrix"),
    ("gdiplus.dll", "GdipCreateSolidFill"),
    ("gdiplus.dll", "GdipSetSolidFillColor"),
    ("gdiplus.dll", "GdipGetSolidFillColor"),
    ("gdiplus.dll", "GdipCreateLineBrush"),
    ("gdiplus.dll", "GdipCreateLineBrushI"),
    ("gdiplus.dll", "GdipCreateLineBrushFromRect"),
    ("gdiplus.dll", "GdipCreateLineBrushFromRectI"),
    ("gdiplus.dll", "GdipCreateLineBrushFromRectWithAngle"),
    ("gdiplus.dll", "GdipSetLinePresetBlend"),
    ("gdiplus.dll", "GdipCloneBrush"),
    ("gdiplus.dll", "GdipDeleteBrush"),
    ("gdiplus.dll", "GdipCreatePen1"),
    ("gdiplus.dll", "GdipCreatePen2"),
    ("gdiplus.dll", "GdipDeletePen"),
    ("gdiplus.dll", "GdipSetPenWidth"),
    ("gdiplus.dll", "GdipGetPenWidth"),
    ("gdiplus.dll", "GdipSetPenColor"),
    ("gdiplus.dll", "GdipSetPenDashStyle"),
    ("gdiplus.dll", "GdipSetPenStartCap"),
    ("gdiplus.dll", "GdipSetPenEndCap"),
    ("gdiplus.dll", "GdipSetPenLineJoin"),
    ("gdiplus.dll", "GdipSetPenLineCap197819"),
    ("gdiplus.dll", "GdipCreatePath"),
    ("gdiplus.dll", "GdipDeletePath"),
    ("gdiplus.dll", "GdipResetPath"),
    ("gdiplus.dll", "GdipStartPathFigure"),
    ("gdiplus.dll", "GdipClosePathFigure"),
    ("gdiplus.dll", "GdipClosePathFigures"),
    ("gdiplus.dll", "GdipSetPathFillMode"),
    ("gdiplus.dll", "GdipGetPointCount"),
    ("gdiplus.dll", "GdipGetPathWorldBounds"),
    ("gdiplus.dll", "GdipAddPathLine"),
    ("gdiplus.dll", "GdipAddPathLineI"),
    ("gdiplus.dll", "GdipAddPathLine2"),
    ("gdiplus.dll", "GdipAddPathPolygon"),
    ("gdiplus.dll", "GdipAddPathRectangle"),
    ("gdiplus.dll", "GdipAddPathRectangleI"),
    ("gdiplus.dll", "GdipAddPathEllipse"),
    ("gdiplus.dll", "GdipAddPathEllipseI"),
    ("gdiplus.dll", "GdipAddPathArc"),
    ("gdiplus.dll", "GdipAddPathArcI"),
    ("gdiplus.dll", "GdipAddPathPie"),
    ("gdiplus.dll", "GdipAddPathBezier"),
    ("gdiplus.dll", "GdipAddPathBeziers"),
    ("gdiplus.dll", "GdipTransformPath"),
    ("gdiplus.dll", "GdipDrawPath"),
    ("gdiplus.dll", "GdipFillPath"),
    ("gdiplus.dll", "GdipDrawLine"),
    ("gdiplus.dll", "GdipDrawLineI"),
    ("gdiplus.dll", "GdipDrawLines"),
    ("gdiplus.dll", "GdipDrawRectangle"),
    ("gdiplus.dll", "GdipDrawRectangleI"),
    ("gdiplus.dll", "GdipFillRectangle"),
    ("gdiplus.dll", "GdipFillRectangleI"),
    ("gdiplus.dll", "GdipDrawEllipse"),
    ("gdiplus.dll", "GdipDrawEllipseI"),
    ("gdiplus.dll", "GdipFillEllipse"),
    ("gdiplus.dll", "GdipFillEllipseI"),
    ("gdiplus.dll", "GdipDrawArc"),
    ("gdiplus.dll", "GdipDrawPie"),
    ("gdiplus.dll", "GdipFillPie"),
    ("gdiplus.dll", "GdipDrawBezier"),
    ("gdiplus.dll", "GdipDrawPolygon"),
    ("gdiplus.dll", "GdipFillPolygon"),
    ("gdiplus.dll", "GdipFillPolygon2"),
    ("gdiplus.dll", "GdipCreateFontFamilyFromName"),
    ("gdiplus.dll", "GdipGetGenericFontFamilySansSerif"),
    ("gdiplus.dll", "GdipGetGenericFontFamilySerif"),
    ("gdiplus.dll", "GdipGetGenericFontFamilyMonospace"),
    ("gdiplus.dll", "GdipDeleteFontFamily"),
    ("gdiplus.dll", "GdipCreateFont"),
    ("gdiplus.dll", "GdipDeleteFont"),
    ("gdiplus.dll", "GdipCreateStringFormat"),
    ("gdiplus.dll", "GdipDeleteStringFormat"),
    ("gdiplus.dll", "GdipSetStringFormatAlign"),
    ("gdiplus.dll", "GdipSetStringFormatLineAlign"),
    ("gdiplus.dll", "GdipDrawString"),
    ("gdiplus.dll", "GdipMeasureString"),
];
