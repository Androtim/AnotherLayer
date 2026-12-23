//! Runtime hook adapters bridging `linux64_exec` to `al_hle::win64_os_ext::*`,
//! plus sandboxed child-process and NT pipe/file helpers used by those hooks.
//!
//! Extracted from `linux64_exec.rs` to keep the main runtime engine well below the
//! repository `max-blob-size` limit on both LF and CRLF checkouts.

use super::*;

fn crt_hook_fopen_path(path: &str, mode: &str) -> Result<*mut c_void, i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    let fd = open_crt_fd_by_path(&env, path, mode)?;
    set_crt_errno(&env, 0);
    // SAFETY: `fd` was just inserted into `env.crt_fds`.
    Ok(unsafe { alloc_crt_stream_for_fd(&env, fd) })
}

fn crt_hook_stream_seek(stream: *mut c_void, offset: i64, origin: i32) -> Result<i64, i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    if crt_stream_std_fd(&env, stream).is_some() {
        return Err(29);
    }
    let (fd, unget_len) = {
        let streams = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(st) = streams.get(&(stream as usize)) else {
            return Err(9);
        };
        (st.fd, st.unget_buf.len() as i64)
    };
    let eff_offset = if origin == 1 {
        offset.checked_sub(unget_len).ok_or(22)?
    } else {
        offset
    };
    let new_pos = unsafe { hle_crt_lseeki64(fd, eff_offset, origin) };
    if new_pos < 0 {
        return Err(*env.crt_data.errno_val);
    }
    if let Some(st) = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_mut(&(stream as usize))
    {
        st.unget_buf.clear();
        st.eof = false;
    }
    Ok(new_pos)
}

fn crt_hook_stream_tell(stream: *mut c_void) -> Result<i64, i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    if crt_stream_std_fd(&env, stream).is_some() {
        return Err(29);
    }
    let mut pos = 0i64;
    if unsafe { hle_crt_fgetpos(stream, &mut pos) } == 0 {
        Ok(pos)
    } else {
        Err(*env.crt_data.errno_val)
    }
}

fn crt_hook_stream_eof(stream: *mut c_void) -> Option<i32> {
    let env = LinuxExecEnv::get_env()?;
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        return if std_fd == 0 {
            Some(i32::from(
                env.crt_stdin
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .eof,
            ))
        } else {
            Some(0)
        };
    }
    let res = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map(|st| i32::from(st.eof));
    res
}

fn crt_hook_stream_error(stream: *mut c_void) -> Option<i32> {
    let env = LinuxExecEnv::get_env()?;
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        return if std_fd == 0 {
            Some(i32::from(
                env.crt_stdin
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .err,
            ))
        } else {
            Some(0)
        };
    }
    let res = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .map(|st| i32::from(st.err));
    res
}

fn crt_hook_stream_read_byte(
    stream: *mut c_void,
) -> al_hle::win64_os_ext::crt_gdi_ext::CrtReadByte {
    use al_hle::win64_os_ext::crt_gdi_ext::CrtReadByte;
    let Some(env) = LinuxExecEnv::get_env() else {
        return CrtReadByte::UnknownStream;
    };
    if let Some(std_fd) = crt_stream_std_fd(&env, stream) {
        if std_fd != 0 {
            return CrtReadByte::Eof;
        }
        let mut b = [0u8; 1];
        if read_crt_stdin_bytes(&env, &mut b) == 1 {
            return CrtReadByte::Byte(b[0]);
        }
        let is_err = env
            .crt_stdin
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .err;
        return if is_err {
            CrtReadByte::Error
        } else {
            CrtReadByte::Eof
        };
    }
    let known = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&(stream as usize));
    if !known {
        return CrtReadByte::UnknownStream;
    }
    let mut b = [0u8; 1];
    if unsafe { read_crt_stream(&env, stream, &mut b) } == 1 {
        return CrtReadByte::Byte(b[0]);
    }
    let is_err = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(stream as usize))
        .is_some_and(|st| st.err);
    if is_err {
        CrtReadByte::Error
    } else {
        CrtReadByte::Eof
    }
}

fn crt_hook_resolve_host_path(raw_path: &str) -> Option<PathBuf> {
    LinuxExecEnv::get_env().map(|env| resolve_linux_path(&env, raw_path))
}

fn crt_hook_malloc(size: usize) -> *mut c_void {
    unsafe { hle_crt_malloc(size) }
}

fn crt_hook_set_errno(code: i32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        set_crt_errno(&env, code);
    }
}

fn crt_hook_chdir_w(raw: &str) -> Result<(), i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    set_guest_cwd(&env, raw).map_err(|_| 2)
}

fn crt_hook_getcwd_w() -> Option<String> {
    LinuxExecEnv::get_env().map(|env| current_guest_cwd(&env))
}

pub(super) static LINUX_CRT_HOOKS: al_hle::win64_os_ext::crt_gdi_ext::CrtRuntimeHooks =
    al_hle::win64_os_ext::crt_gdi_ext::CrtRuntimeHooks {
        fopen_path: crt_hook_fopen_path,
        stream_seek: crt_hook_stream_seek,
        stream_tell: crt_hook_stream_tell,
        stream_eof: crt_hook_stream_eof,
        stream_error: crt_hook_stream_error,
        stream_read_byte: crt_hook_stream_read_byte,
        resolve_host_path: crt_hook_resolve_host_path,
        crt_malloc: crt_hook_malloc,
        set_errno: crt_hook_set_errno,
        set_last_error,
        chdir_w: crt_hook_chdir_w,
        getcwd_w: crt_hook_getcwd_w,
    };

pub(super) struct LinuxCrtHooksGuard;
impl Drop for LinuxCrtHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::crt_gdi_ext::set_runtime_crt_hooks(None);
    }
}

fn gb3_hook_resolve_open_file_path(handle: u64) -> Option<PathBuf> {
    let env = LinuxExecEnv::get_env()?;
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned()?;
    let guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(
        env.vfs
            .host_to_guest_win32_path(&guard.host_path)
            .unwrap_or_else(|| guard.host_path.clone()),
    )
}

pub(super) fn gb3_hook_is_open_pipe_handle(handle: u64) -> bool {
    if matches!(
        handle,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) {
        return true;
    }
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
    })
}

pub(super) fn gb3_hook_create_pipe_handles() -> Option<(u64, u64)> {
    let env = LinuxExecEnv::get_env()?;
    let r = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let w = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let pipe = Arc::new(LinuxPipeState::new_anon(w));
    let mut pipes = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    pipes.insert(r, Arc::clone(&pipe));
    pipes.insert(w, pipe);
    Some((r, w))
}

fn gb3_hook_heap_alloc_size(ptr: *const c_void) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let allocs = env.heap_shard(ptr as usize);
    allocs.get(&(ptr as usize)).map(|entry| entry.layout.size())
}

pub(super) fn gb3_hook_poll_window_input() {
    if let Some(env) = LinuxExecEnv::get_env() {
        pump_virtual_hwnd_events(&env);
    }
}

pub(super) static LINUX_GODOT_BATCH3_HOOKS:
    al_hle::win64_os_ext::godot_batch3::GodotBatch3RuntimeHooks =
    al_hle::win64_os_ext::godot_batch3::GodotBatch3RuntimeHooks {
        resolve_open_file_path: gb3_hook_resolve_open_file_path,
        is_open_pipe_handle: gb3_hook_is_open_pipe_handle,
        create_pipe_handles: gb3_hook_create_pipe_handles,
        heap_alloc_size: gb3_hook_heap_alloc_size,
        poll_window_input: gb3_hook_poll_window_input,
        sync_pointer_lock: gb3_sync_pointer_lock,
    };

pub(super) struct LinuxGodotBatch3HooksGuard;
impl Drop for LinuxGodotBatch3HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_batch3::set_runtime_hooks(None);
    }
}

fn gb4_hook_winsock_connect(sock: u64, addr: SandboxSockAddr) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return SOCKET_ERROR;
    };
    env.winsock.connect(sock, addr, &env.recorder)
}

fn gb4_hook_winsock_set_last_error(err: i32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.winsock.set_last_error(err);
    }
}

fn gb4_hook_query_open_file_info(
    handle: u64,
) -> Option<al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta> {
    let env = LinuxExecEnv::get_env()?;
    let file_entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned();
    if let Some(entry) = file_entry {
        let guard = entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let meta = guard.file.metadata().ok()?;
        return Some(al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta {
            size: meta.len(),
            cursor: guard.cursor,
            delete_on_close: guard.delete_on_close,
            is_dir: meta.is_dir(),
            created_100ns: system_time_to_filetime_100ns(meta.created().ok()),
            accessed_100ns: system_time_to_filetime_100ns(meta.accessed().ok()),
            modified_100ns: system_time_to_filetime_100ns(meta.modified().ok()),
            access_mask: 0x0012_019F,
            mode_flags: 0x20,
        });
    }
    let pipe_entry = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned();
    if let Some(pipe) = pipe_entry {
        return Some(al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta {
            access_mask: pipe.access_mask_for(handle),
            mode_flags: 0x20,
            ..Default::default()
        });
    }
    if matches!(
        handle,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) {
        let access_mask = if handle == STD_INPUT_SENTINEL {
            0x0012_0089
        } else {
            0x0012_0116
        };
        return Some(al_hle::win64_os_ext::godot_batch4::OpenFileBasicMeta {
            access_mask,
            mode_flags: 0x20,
            ..Default::default()
        });
    }
    None
}

pub(super) static LINUX_GODOT_BATCH4_HOOKS:
    al_hle::win64_os_ext::godot_batch4::GodotBatch4RuntimeHooks =
    al_hle::win64_os_ext::godot_batch4::GodotBatch4RuntimeHooks {
        set_errno: crt_hook_set_errno,
        winsock_connect: gb4_hook_winsock_connect,
        winsock_set_last_error: gb4_hook_winsock_set_last_error,
        query_open_file_info: gb4_hook_query_open_file_info,
    };

pub(super) struct LinuxGodotBatch4HooksGuard;
impl Drop for LinuxGodotBatch4HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_batch4::set_runtime_hooks(None);
    }
}

fn bw_hook_open_osfhandle(osfhandle: isize, _flags: i32) -> Result<Option<i32>, i32> {
    if osfhandle == 0 || osfhandle == -1 {
        return Err(22);
    }
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    let h = osfhandle as usize as u64;
    let file_arc = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned();
    if let Some(open_arc) = file_arc {
        let fd = env.next_crt_fd.fetch_add(1, Ordering::Relaxed);
        env.crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                fd,
                CrtFdEntry {
                    file: open_arc,
                    win_handle: h,
                },
            );
        return Ok(Some(fd));
    }
    if matches!(
        h,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) || env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h)
    {
        return Ok(None);
    }
    Err(9)
}

fn bw_hook_close_fd(fd: i32) -> Result<bool, i32> {
    let env = LinuxExecEnv::get_env().ok_or(9)?;
    let removed_fd = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&fd);
    let Some(entry) = removed_fd else {
        return Ok(false);
    };
    {
        let mut f = entry
            .file
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = f.file.flush();
    }
    if Arc::strong_count(&entry.file) <= 2 {
        let removed_file = env
            .files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&entry.win_handle);
        drop(entry);
        if let Some(arc) = removed_file {
            if Arc::strong_count(&arc) == 1 {
                let g = arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if g.delete_on_close {
                    let _ = fs::remove_file(&g.host_path);
                }
            }
        }
    }
    Ok(true)
}

fn bw_hook_enum_modules() -> Vec<usize> {
    let Some(env) = LinuxExecEnv::get_env() else {
        return Vec::new();
    };
    let mut out = vec![env.guest_base as usize];
    {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &base in mods.keys() {
            if base != env.guest_base {
                out.push(base as usize);
            }
        }
    }
    let hmods = env
        .hmod_to_canonical
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &h in hmods.keys() {
        out.push(h as usize);
    }
    out
}

fn bw_hook_module_base_name(h_module: *mut c_void) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let full = module_file_name_str(&env, h_module)?;
    let base = full.rsplit(['\\', '/']).next().unwrap_or(&full);
    Some(base.to_owned())
}

fn bw_hook_mapped_file_guest_path(addr: usize) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let a = addr as u64;
    if a >= env.guest_base && a < env.guest_base.saturating_add(env.guest_size) {
        return module_file_name_str(&env, ptr::null_mut());
    }
    {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for m in mods.values() {
            if a >= m.base_addr && a < m.base_addr.saturating_add(m.image_size) {
                return Some(m.guest_path.clone());
            }
        }
    }
    {
        let hmods = env
            .hmod_to_canonical
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (&base, canon) in hmods.iter() {
            if a >= base && a < base.saturating_add(0x10000) {
                return Some(format!("C:\\Windows\\System32\\{canon}"));
            }
        }
    }
    let views = env
        .mapped_views
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (&base, view) in views.iter() {
        if a >= base && a < base.saturating_add(view.view_len as u64) {
            if let Some(ref f_arc) = view.file {
                let guard = f_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let fname = guard
                    .host_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("mapped.bin");
                return Some(format!("T:\\{fname}"));
            }
        }
    }
    None
}

fn bw_hook_lookup_window_class(
    key: Result<&str, u16>,
) -> Option<al_hle::win64_os_ext::bgfx_wgpu_100::RuntimeWindowClassMeta> {
    let env = LinuxExecEnv::get_env()?;
    match key {
        Ok(name) => {
            let classes = env
                .window_classes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let &(atom, wndproc, _) = classes.get(&name.to_ascii_lowercase())?;
            Some(
                al_hle::win64_os_ext::bgfx_wgpu_100::RuntimeWindowClassMeta {
                    atom,
                    wndproc,
                    class_name: name.to_owned(),
                },
            )
        }
        Err(atom) => {
            let (wndproc, _) = env
                .atom_to_wndproc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&atom)
                .copied()?;
            Some(
                al_hle::win64_os_ext::bgfx_wgpu_100::RuntimeWindowClassMeta {
                    atom,
                    wndproc,
                    class_name: format!("atom#{atom}"),
                },
            )
        }
    }
}

fn bw_hook_spawn_conpty_process(
    req: &al_hle::win64_os_ext::bgfx_wgpu_100::ConPtySpawnRequest,
) -> Result<al_hle::win64_os_ext::bgfx_wgpu_100::ConPtySpawnResult, u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_INVALID_HANDLE)?;
    let pty = al_hle::win64_os_ext::default_os_ext()
        .alacritty_ext
        .pseudo_console_pty(req.hpcon)
        .ok_or(ERROR_INVALID_HANDLE)?;
    let argv = al_hle::win64_os_ext::conpty_linux::parse_win32_command_line(
        req.app_name.as_deref(),
        req.cmd_line.as_deref(),
    );
    let Some((prog, args)) = al_hle::win64_os_ext::conpty_linux::resolve_conpty_command(&argv)
    else {
        env.recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.conpty_spawn_denied",
            None,
            format!("ConPTY CreateProcessW rejected command argv={argv:?}"),
            BTreeMap::new(),
        );
        return Err(ERROR_FILE_NOT_FOUND);
    };
    let cwd_path = req
        .current_dir
        .as_deref()
        .filter(|s| s.starts_with('/'))
        .map(std::path::Path::new);
    let child = pty.spawn_child(&prog, &args, cwd_path).map_err(|err| {
        env.recorder.emit_event(
            SubsystemDomain::Hle,
            "hle.conpty_spawn_failed",
            None,
            format!("ConPTY spawn failed for {}: {err}", prog.display()),
            BTreeMap::new(),
        );
        ERROR_ACCESS_DENIED
    })?;
    let pid = child.id();
    let h_process = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let h_thread = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h_process,
            Arc::new(Mutex::new(ConPtyChildState {
                child: Some(child),
                pid,
                exit_code: None,
                io_pump: None,
            })),
        );
    env.conpty_child_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h_thread);
    env.recorder.emit_event(
        SubsystemDomain::Hle,
        "hle.conpty_spawn",
        None,
        format!("ConPTY spawned {} (pid={pid})", prog.display()),
        BTreeMap::new(),
    );
    Ok(al_hle::win64_os_ext::bgfx_wgpu_100::ConPtySpawnResult {
        h_process: h_process as usize,
        h_thread: h_thread as usize,
        process_id: pid,
        thread_id: pid,
    })
}

const CHILD_PROCESS_DEPTH_ENV: &str = "AL_CHILD_DEPTH";
pub(super) const SHARED_SANDBOX_C_ROOT_ENV: &str = "AL_SANDBOX_C_ROOT";
pub(super) const MAX_CHILD_PROCESS_DEPTH: u32 = 16;
const STARTF_USESTDHANDLES: u32 = 0x0000_0100;
pub(super) const PROCESS_INFORMATION_BYTES: usize = 24;
const STARTUPINFO_MIN_BYTES: u32 = 104;
const STARTUPINFOEX_MIN_BYTES: u32 = 112;
const PROC_THREAD_ATTR_MAGIC_AL: u64 = 0x414C_5054_414C_0001;
const PROC_THREAD_ATTR_HEADER_BYTES_AL: usize = 32;
const PROC_THREAD_ATTR_ENTRY_BYTES_AL: usize = 24;
const PROC_THREAD_ATTR_MAX_COUNT_AL: u32 = 1024;
pub(super) const MAX_CREATE_PROCESS_STR_LEN: usize = 32 * 1024;

pub(super) fn check_child_process_depth(current_depth: u32) -> Result<u32, u32> {
    if current_depth >= MAX_CHILD_PROCESS_DEPTH {
        Err(ERROR_ACCESS_DENIED)
    } else {
        Ok(current_depth + 1)
    }
}

pub(super) fn validate_shared_sandbox_c_root(raw: &str) -> Option<PathBuf> {
    if raw.is_empty() || raw.contains('\0') {
        return None;
    }
    let path = Path::new(raw);
    if !path.is_absolute() || !path.is_dir() {
        return None;
    }
    let canon = fs::canonicalize(path).ok()?;
    let temp_canon = fs::canonicalize(std::env::temp_dir()).ok()?;
    if canon.parent() != Some(temp_canon.as_path()) {
        return None;
    }
    let leaf = canon.file_name().and_then(|n| n.to_str())?;
    if !leaf.starts_with("al_win_c_") {
        return None;
    }
    Some(canon)
}

fn current_child_process_depth() -> u32 {
    std::env::var(CHILD_PROCESS_DEPTH_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
}

pub(super) fn format_al_run_guest_args(args: &[String]) -> String {
    let mut out = String::new();
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        if arg.is_empty() {
            out.push_str("''");
            continue;
        }
        let needs_quote = arg
            .chars()
            .any(|c| c.is_whitespace() || c == '"' || c == '\'' || c == '\\');
        if !needs_quote {
            out.push_str(arg);
            continue;
        }
        out.push('\'');
        for ch in arg.chars() {
            if ch == '\'' {
                out.push_str("'\\''");
            } else {
                out.push(ch);
            }
        }
        out.push('\'');
    }
    out
}

fn is_valid_win64_pe32_plus_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut dos = [0u8; 64];
    if f.read_exact(&mut dos).is_err() || &dos[0..2] != b"MZ" {
        return false;
    }
    let e_lfanew = u32::from_le_bytes([dos[0x3c], dos[0x3d], dos[0x3e], dos[0x3f]]) as u64;
    if e_lfanew < 64 || f.seek(SeekFrom::Start(e_lfanew)).is_err() {
        return false;
    }
    let mut hdr = [0u8; 26];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    if &hdr[0..4] != b"PE\0\0" {
        return false;
    }
    let machine = u16::from_le_bytes([hdr[4], hdr[5]]);
    let opt_size = u16::from_le_bytes([hdr[20], hdr[21]]);
    let opt_magic = u16::from_le_bytes([hdr[24], hdr[25]]);
    machine == 0x8664 && opt_size >= 2 && opt_magic == 0x020b
}

fn strip_safe_win32_device_prefix(raw: &str) -> Option<&str> {
    let after = if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest
    } else if let Some(rest) = raw.strip_prefix(r"\??\") {
        rest
    } else if let Some(rest) = raw.strip_prefix("//?/") {
        rest
    } else {
        if raw.starts_with(r"\\") || raw.starts_with("//") {
            return None;
        }
        return Some(raw);
    };
    let bytes = after.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        Some(after)
    } else {
        None
    }
}

fn has_traversal_segment(raw: &str) -> bool {
    raw.split(['\\', '/']).any(|seg| {
        let trimmed = seg.trim_end_matches(' ');
        trimmed == ".." || (trimmed.contains("..") && trimmed.trim_matches('.').is_empty())
    })
}

fn canonical_sandbox_mount_roots(env: &LinuxExecEnv) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for drive in ["T:\\", "D:\\", "C:\\"] {
        if let Ok((root, _)) = env.vfs.resolve_guest_path(drive) {
            let canon = fs::canonicalize(&root).unwrap_or(root);
            // Never treat the host filesystem root `/` as a sandbox workspace root.
            if canon.components().count() >= 2 && !roots.contains(&canon) {
                roots.push(canon);
            }
        }
    }
    roots
}

fn resolve_strict_sandbox_win32_path(env: &LinuxExecEnv, raw: &str) -> Option<(PathBuf, PathBuf)> {
    let trimmed = raw.trim_end_matches('\0').trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_CREATE_PROCESS_STR_LEN
        || trimmed.contains('\0')
        || trimmed.chars().any(char::is_control)
    {
        return None;
    }
    let stripped = strip_safe_win32_device_prefix(trimmed)?;
    if stripped.starts_with('/') || has_traversal_segment(stripped) {
        return None;
    }
    let (mount_root, host_candidate) = env.vfs.resolve_guest_path(stripped).ok()?;
    let mount_canon = fs::canonicalize(&mount_root).unwrap_or(mount_root);
    if mount_canon.components().count() < 2 {
        return None;
    }
    let resolved = if host_candidate.exists() {
        host_candidate
    } else {
        resolve_case_insensitive_linux_path(host_candidate)
    };
    let canon = fs::canonicalize(&resolved).ok()?;
    if !canon.starts_with(&mount_canon) {
        return None;
    }
    Some((mount_canon, canon))
}

fn resolve_strict_sandbox_posix_path(env: &LinuxExecEnv, raw: &str) -> Option<(PathBuf, PathBuf)> {
    let trimmed = raw.trim_end_matches('\0').trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_CREATE_PROCESS_STR_LEN
        || trimmed.contains('\0')
        || trimmed.chars().any(char::is_control)
        || trimmed.starts_with(r"\\")
        || trimmed.starts_with("//")
        || has_traversal_segment(trimmed)
        || !trimmed.starts_with('/')
    {
        return None;
    }
    let mut posix_parts: Vec<&str> = Vec::new();
    push_posix_segments(&mut posix_parts, trimmed).ok()?;
    let posix_norm = format!("/{}", posix_parts.join("/"));
    let candidate = PathBuf::from(posix_norm);
    let resolved = if candidate.exists() {
        candidate
    } else {
        resolve_case_insensitive_linux_path(candidate)
    };
    let canon = fs::canonicalize(&resolved).ok()?;
    for mount_root in canonical_sandbox_mount_roots(env) {
        if canon.starts_with(&mount_root) {
            return Some((mount_root, canon));
        }
    }
    None
}

fn resolve_strict_sandbox_path(env: &LinuxExecEnv, raw: &str) -> Option<(PathBuf, PathBuf)> {
    resolve_strict_sandbox_win32_path(env, raw)
        .or_else(|| resolve_strict_sandbox_posix_path(env, raw))
}

pub(super) const MAX_CREATE_PROCESS_ARGS: usize = 4096;

/// Splits a Win32 `CreateProcessA/W` command line using standard backslash/quote
/// rules without silently truncating at ConPTY's 1024-argument cap.
/// Returns `Err(ERROR_ACCESS_DENIED)` if input exceeds `MAX_CREATE_PROCESS_STR_LEN`,
/// contains a NUL byte, or exceeds `MAX_CREATE_PROCESS_ARGS`.
pub(super) fn split_win32_child_args(input: &str) -> Result<Vec<String>, u32> {
    if input.len() > MAX_CREATE_PROCESS_STR_LEN || input.contains('\0') {
        return Err(ERROR_ACCESS_DENIED);
    }
    let mut out = Vec::new();
    let mut chars = input.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if out.len() >= MAX_CREATE_PROCESS_ARGS {
            return Err(ERROR_ACCESS_DENIED);
        }
        let mut arg = String::new();
        let mut in_quotes = false;
        let mut backslashes = 0usize;
        for ch in chars.by_ref() {
            if ch == '\\' {
                backslashes += 1;
                continue;
            }
            if ch == '"' {
                for _ in 0..(backslashes / 2) {
                    arg.push('\\');
                }
                if backslashes % 2 == 1 {
                    arg.push('"');
                } else {
                    in_quotes = !in_quotes;
                }
                backslashes = 0;
                continue;
            }
            for _ in 0..backslashes {
                arg.push('\\');
            }
            backslashes = 0;
            if !in_quotes && ch.is_whitespace() {
                break;
            }
            arg.push(ch);
        }
        for _ in 0..backslashes {
            arg.push('\\');
        }
        out.push(arg);
    }
    Ok(out)
}

pub(super) fn resolve_sandboxed_pe64_target(
    env: &LinuxExecEnv,
    app_name: Option<&str>,
    cmd_line: Option<&str>,
) -> Result<(PathBuf, Vec<String>), u32> {
    if let Some(app) = app_name {
        if app.len() > MAX_CREATE_PROCESS_STR_LEN || app.contains('\0') {
            return Err(ERROR_ACCESS_DENIED);
        }
    }
    let parsed_cmd = match cmd_line {
        Some(cmd) => split_win32_child_args(cmd)?,
        None => Vec::new(),
    };
    let (target_token, child_args) = match app_name.map(str::trim).filter(|s| !s.is_empty()) {
        Some(app) => {
            let args = if parsed_cmd.len() > 1 {
                parsed_cmd[1..].to_vec()
            } else {
                Vec::new()
            };
            (app.to_owned(), args)
        }
        None => {
            let Some(first) = parsed_cmd.first() else {
                return Err(ERROR_ACCESS_DENIED);
            };
            (first.clone(), parsed_cmd[1..].to_vec())
        }
    };
    let target_trimmed = target_token.trim();
    if target_trimmed.is_empty() || target_trimmed.chars().any(char::is_control) {
        return Err(ERROR_ACCESS_DENIED);
    }
    let Some(stripped) = strip_safe_win32_device_prefix(target_trimmed) else {
        return Err(ERROR_ACCESS_DENIED);
    };
    if has_traversal_segment(stripped) {
        return Err(ERROR_ACCESS_DENIED);
    }

    let bytes = stripped.as_bytes();
    let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let has_exe_ext = stripped
        .rsplit(['\\', '/'])
        .next()
        .is_some_and(|name| name.to_ascii_lowercase().ends_with(".exe"));

    let mut candidates = Vec::new();
    let push_with_exe = |out: &mut Vec<String>, base: String| {
        out.push(base.clone());
        if !has_exe_ext {
            out.push(format!("{base}.exe"));
        }
    };

    if has_drive {
        push_with_exe(&mut candidates, stripped.to_owned());
    } else if stripped.starts_with('/') {
        push_with_exe(&mut candidates, stripped.replace('\\', "/"));
    } else if stripped.starts_with('\\') {
        let cwd = current_guest_cwd(env);
        if cwd.starts_with('/') {
            push_with_exe(
                &mut candidates,
                format!("/{}", stripped.trim_start_matches('\\').replace('\\', "/")),
            );
        } else {
            let drive = if cwd.len() >= 2 && cwd.as_bytes()[1] == b':' {
                cwd.as_bytes()[0].to_ascii_uppercase() as char
            } else {
                'T'
            };
            push_with_exe(&mut candidates, format!("{drive}:{stripped}"));
            push_with_exe(
                &mut candidates,
                format!("/{}", stripped.trim_start_matches('\\').replace('\\', "/")),
            );
        }
    } else {
        let cwd = current_guest_cwd(env);
        if cwd.starts_with('/') {
            let cwd_trim = cwd.trim_end_matches('/');
            let rel_posix = stripped.replace('\\', "/");
            push_with_exe(&mut candidates, format!("{cwd_trim}/{rel_posix}"));
        } else if cwd.len() >= 2
            && cwd.as_bytes()[0].is_ascii_alphabetic()
            && cwd.as_bytes()[1] == b':'
        {
            let cwd_trim = cwd.trim_end_matches(['\\', '/']);
            push_with_exe(&mut candidates, format!("{cwd_trim}\\{stripped}"));
        }
        if let Some(pos) = env.guest_exe_path.rfind(['\\', '/']) {
            let exe_dir = &env.guest_exe_path[..pos];
            if exe_dir.starts_with('/') {
                let dir_trim = exe_dir.trim_end_matches('/');
                let rel_posix = stripped.replace('\\', "/");
                push_with_exe(&mut candidates, format!("{dir_trim}/{rel_posix}"));
            } else if exe_dir.len() >= 2
                && exe_dir.as_bytes()[0].is_ascii_alphabetic()
                && exe_dir.as_bytes()[1] == b':'
            {
                let dir_trim = exe_dir.trim_end_matches(['\\', '/']);
                push_with_exe(&mut candidates, format!("{dir_trim}\\{stripped}"));
            }
        }
        push_with_exe(&mut candidates, format!("T:\\{stripped}"));
    }

    for cand in candidates {
        let Some((_root, canon)) = resolve_strict_sandbox_path(env, &cand) else {
            continue;
        };
        if canon.is_file() && is_valid_win64_pe32_plus_file(&canon) {
            return Ok((canon, child_args));
        }
    }
    Err(ERROR_ACCESS_DENIED)
}

pub(super) fn resolve_sandboxed_child_cwd(
    env: &LinuxExecEnv,
    current_dir: Option<&str>,
) -> Result<PathBuf, u32> {
    if let Some(dir) = current_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let Some((_root, canon)) = resolve_strict_sandbox_path(env, dir) else {
            return Err(ERROR_ACCESS_DENIED);
        };
        if !canon.is_dir() {
            return Err(ERROR_DIRECTORY);
        }
        return Ok(canon);
    }
    let cwd = current_guest_cwd(env);
    if let Some((_root, canon)) = resolve_strict_sandbox_path(env, &cwd) {
        if canon.is_dir() {
            return Ok(canon);
        }
    }
    std::env::current_dir().map_err(|_| ERROR_ACCESS_DENIED)
}

enum ChildStdTarget {
    Inherit,
    Null,
    File(File),
    Pipe {
        pipe: Arc<LinuxPipeState>,
        is_server: bool,
        anon_writer_token: Option<u64>,
    },
}

impl ChildStdTarget {
    fn to_stdio(&self) -> std::process::Stdio {
        match self {
            Self::Inherit => std::process::Stdio::inherit(),
            Self::Null => std::process::Stdio::null(),
            Self::File(f) => f
                .try_clone()
                .map(std::process::Stdio::from)
                .unwrap_or_else(|_| std::process::Stdio::null()),
            Self::Pipe { .. } => std::process::Stdio::piped(),
        }
    }
}

fn classify_std_handle(env: &LinuxExecEnv, h: u64, is_input: bool) -> ChildStdTarget {
    if h == 0 || h == u64::MAX {
        return ChildStdTarget::Null;
    }
    if matches!(
        h,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) {
        return ChildStdTarget::Inherit;
    }
    if let Some(file_arc) = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned()
    {
        let guard = file_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        return guard
            .file
            .try_clone()
            .map(ChildStdTarget::File)
            .unwrap_or(ChildStdTarget::Null);
    }
    if let Some(pipe) = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned()
    {
        let is_server = pipe.is_server_handle(h);
        let anon_writer_token = if !is_input && (pipe.is_anon || !is_server) {
            let tok = env.next_handle.fetch_add(1, Ordering::Relaxed);
            pipe.add_writer_handle(tok);
            Some(tok)
        } else {
            None
        };
        return ChildStdTarget::Pipe {
            pipe,
            is_server,
            anon_writer_token,
        };
    }
    ChildStdTarget::Null
}

fn release_unused_pipe_writer_token(env: &LinuxExecEnv, target: &ChildStdTarget) {
    if let ChildStdTarget::Pipe {
        pipe,
        anon_writer_token: Some(tok),
        ..
    } = target
    {
        pipe.remove_writer_handle(*tok);
        drain_pending_pipe_reads(env, pipe);
        pipe.cv.notify_all();
    }
}

unsafe fn startupinfoex_has_pseudoconsole(
    dw_creation_flags: u32,
    lp_startup_info: *mut c_void,
) -> bool {
    if (dw_creation_flags & al_hle::win64_os_ext::conpty_linux::EXTENDED_STARTUPINFO_PRESENT) == 0
        || lp_startup_info.is_null()
    {
        return false;
    }
    let si_base = lp_startup_info.cast::<u8>();
    let cb = unsafe { ptr::read_unaligned(si_base.cast::<u32>()) };
    if cb < STARTUPINFOEX_MIN_BYTES {
        return false;
    }
    let attr_list = unsafe { ptr::read_unaligned(si_base.add(104).cast::<usize>()) };
    if attr_list == 0 {
        return false;
    }
    let base = attr_list as *const u8;
    let magic = unsafe { ptr::read_unaligned(base.cast::<u64>()) };
    if magic != PROC_THREAD_ATTR_MAGIC_AL {
        return false;
    }
    let count = unsafe { ptr::read_unaligned(base.add(12).cast::<u32>()) }
        .min(PROC_THREAD_ATTR_MAX_COUNT_AL);
    for idx in 0..count {
        let off =
            PROC_THREAD_ATTR_HEADER_BYTES_AL + (idx as usize) * PROC_THREAD_ATTR_ENTRY_BYTES_AL;
        let attr = unsafe { ptr::read_unaligned(base.add(off).cast::<usize>()) };
        let cb_size = unsafe { ptr::read_unaligned(base.add(off + 8).cast::<usize>()) };
        let lp_val = unsafe { ptr::read_unaligned(base.add(off + 16).cast::<usize>()) };
        if attr == al_hle::win64_os_ext::conpty_linux::PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE
            && cb_size >= 4
            && lp_val != 0
        {
            return true;
        }
    }
    false
}

unsafe fn write_process_information(
    lp_process_information: *mut c_void,
    h_proc: u64,
    h_thr: u64,
    pid: u32,
) {
    if !lp_process_information.is_null() {
        let out = lp_process_information.cast::<u8>();
        ptr::write_unaligned(out.cast::<usize>(), h_proc as usize);
        ptr::write_unaligned(out.add(8).cast::<usize>(), h_thr as usize);
        ptr::write_unaligned(out.add(16).cast::<u32>(), pid);
        ptr::write_unaligned(out.add(20).cast::<u32>(), pid);
    }
}

unsafe fn zero_process_information(lp_process_information: *mut c_void) {
    if !lp_process_information.is_null() {
        ptr::write_bytes(
            lp_process_information.cast::<u8>(),
            0,
            PROCESS_INFORMATION_BYTES,
        );
    }
}

unsafe fn spawn_sandboxed_win64_child(
    sym_name: &str,
    app_name: Option<&str>,
    cmd_line: Option<&str>,
    current_dir: Option<&str>,
    lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        zero_process_information(lp_process_information);
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let next_depth = match check_child_process_depth(current_child_process_depth()) {
        Ok(d) => d,
        Err(err) => {
            env.recorder
                .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
            env.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.child_process_depth_denied",
                None,
                format!("{sym_name} rejected: child depth limit {MAX_CHILD_PROCESS_DEPTH} reached"),
                BTreeMap::new(),
            );
            zero_process_information(lp_process_information);
            set_last_error(err);
            return 0;
        }
    };
    let (child_pe, child_args) = match resolve_sandboxed_pe64_target(&env, app_name, cmd_line) {
        Ok(pair) => pair,
        Err(err) => {
            env.recorder
                .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
            env.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.child_process_denied",
                None,
                format!(
                    "{sym_name} denied non-sandbox or non-PE32+ target app={app_name:?} cmd={cmd_line:?}"
                ),
                BTreeMap::new(),
            );
            zero_process_information(lp_process_information);
            set_last_error(err);
            return 0;
        }
    };
    let child_cwd = match resolve_sandboxed_child_cwd(&env, current_dir) {
        Ok(d) => d,
        Err(err) => {
            env.recorder
                .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
            zero_process_information(lp_process_information);
            set_last_error(err);
            return 0;
        }
    };
    let Ok(self_exe) = std::env::current_exe() else {
        env.recorder
            .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
        zero_process_information(lp_process_information);
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };

    let (stdin_target, stdout_target, stderr_target) = if !lp_startup_info.is_null() {
        let si = lp_startup_info.cast::<u8>();
        let cb = ptr::read_unaligned(si.cast::<u32>());
        let dw_flags = if cb >= STARTUPINFO_MIN_BYTES {
            ptr::read_unaligned(si.add(0x3C).cast::<u32>())
        } else {
            0
        };
        if (dw_flags & STARTF_USESTDHANDLES) != 0 {
            let h_in = ptr::read_unaligned(si.add(0x50).cast::<u64>());
            let h_out = ptr::read_unaligned(si.add(0x58).cast::<u64>());
            let h_err = ptr::read_unaligned(si.add(0x60).cast::<u64>());
            (
                classify_std_handle(&env, h_in, true),
                classify_std_handle(&env, h_out, false),
                classify_std_handle(&env, h_err, false),
            )
        } else {
            (
                ChildStdTarget::Inherit,
                ChildStdTarget::Inherit,
                ChildStdTarget::Inherit,
            )
        }
    } else {
        (
            ChildStdTarget::Inherit,
            ChildStdTarget::Inherit,
            ChildStdTarget::Inherit,
        )
    };

    let mut cmd = std::process::Command::new(&self_exe);
    cmd.arg("--exec").arg(&child_pe);
    if !env.live_gpu {
        cmd.arg("--no-gpu");
    }
    if !child_args.is_empty() {
        cmd.arg("--guest-args")
            .arg(format_al_run_guest_args(&child_args));
    }
    cmd.current_dir(&child_cwd);
    cmd.env(CHILD_PROCESS_DEPTH_ENV, next_depth.to_string());
    if let Ok((c_root, _)) = env.vfs.resolve_guest_path("C:\\") {
        cmd.env(SHARED_SANDBOX_C_ROOT_ENV, c_root);
    }
    cmd.stdin(stdin_target.to_stdio());
    cmd.stdout(stdout_target.to_stdio());
    cmd.stderr(stderr_target.to_stdio());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            release_unused_pipe_writer_token(&env, &stdout_target);
            release_unused_pipe_writer_token(&env, &stderr_target);
            env.recorder
                .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Stubbed);
            env.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.child_process_spawn_failed",
                None,
                format!(
                    "{sym_name} failed to spawn al-run for {}: {err}",
                    child_pe.display()
                ),
                BTreeMap::new(),
            );
            zero_process_information(lp_process_information);
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
    };

    let stop = Arc::new(AtomicBool::new(false));
    let mut notify_pipe = None;
    let mut threads = Vec::new();

    if let ChildStdTarget::Pipe {
        pipe, is_server, ..
    } = stdin_target
    {
        if let Some(mut child_in) = child.stdin.take() {
            let stop_c = Arc::clone(&stop);
            let pipe_c = Arc::clone(&pipe);
            notify_pipe = Some(Arc::clone(&pipe));
            let read_from_reply = !pipe.is_anon && !is_server;
            if let Ok(th) = std::thread::Builder::new()
                .name("al-child-stdin".to_owned())
                .spawn(move || {
                    let mut tmp = Vec::with_capacity(8192);
                    loop {
                        if stop_c.load(Ordering::Acquire) {
                            break;
                        }
                        let src = if read_from_reply {
                            &pipe_c.reply_buffer
                        } else {
                            &pipe_c.buffer
                        };
                        let mut guard = src
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if guard.is_empty() {
                            let eof = pipe_c.is_anon
                                && pipe_c
                                    .write_handles
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .is_empty();
                            if eof || stop_c.load(Ordering::Acquire) {
                                break;
                            }
                            let _ = pipe_c.cv.wait_timeout(guard, Duration::from_millis(25));
                            continue;
                        }
                        let n = guard.len().min(8192);
                        tmp.clear();
                        tmp.extend(guard.drain(..n));
                        drop(guard);
                        if child_in.write_all(&tmp).is_err() {
                            break;
                        }
                    }
                })
            {
                threads.push(th);
            }
        }
    }

    let spawn_out_pump = |env: &Arc<LinuxExecEnv>,
                          target: ChildStdTarget,
                          reader_opt: Option<Box<dyn Read + Send>>,
                          name: &'static str,
                          threads: &mut Vec<std::thread::JoinHandle<()>>| {
        if let ChildStdTarget::Pipe {
            pipe,
            is_server,
            anon_writer_token,
            ..
        } = target
        {
            if let Some(mut reader) = reader_opt {
                let env_c = Arc::clone(env);
                let pipe_thread = Arc::clone(&pipe);
                let write_to_reply = !pipe.is_anon && is_server;
                if let Ok(th) = std::thread::Builder::new()
                    .name(name.to_owned())
                    .spawn(move || {
                        let mut buf = [0u8; 8192];
                        loop {
                            match reader.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    let dst = if write_to_reply {
                                        &pipe_thread.reply_buffer
                                    } else {
                                        &pipe_thread.buffer
                                    };
                                    let mut guard = dst
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    guard.extend(&buf[..n]);
                                    drop(guard);
                                    drain_pending_pipe_reads(&env_c, &pipe_thread);
                                    pipe_thread.cv.notify_all();
                                }
                            }
                        }
                        if let Some(tok) = anon_writer_token {
                            pipe_thread.remove_writer_handle(tok);
                        }
                        drain_pending_pipe_reads(&env_c, &pipe_thread);
                        pipe_thread.cv.notify_all();
                    })
                {
                    threads.push(th);
                } else if let Some(tok) = anon_writer_token {
                    pipe.remove_writer_handle(tok);
                    drain_pending_pipe_reads(env, &pipe);
                    pipe.cv.notify_all();
                }
            } else if let Some(tok) = anon_writer_token {
                pipe.remove_writer_handle(tok);
                drain_pending_pipe_reads(env, &pipe);
                pipe.cv.notify_all();
            }
        }
    };

    let stdout_reader = child
        .stdout
        .take()
        .map(|s| Box::new(s) as Box<dyn Read + Send>);
    let stderr_reader = child
        .stderr
        .take()
        .map(|s| Box::new(s) as Box<dyn Read + Send>);
    spawn_out_pump(
        &env,
        stdout_target,
        stdout_reader,
        "al-child-stdout",
        &mut threads,
    );
    spawn_out_pump(
        &env,
        stderr_target,
        stderr_reader,
        "al-child-stderr",
        &mut threads,
    );

    let io_pump = if threads.is_empty() {
        None
    } else {
        Some(ChildIoPump {
            stop,
            notify_pipe,
            threads,
        })
    };

    let pid = child.id();
    let h_process = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let h_thread = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h_process,
            Arc::new(Mutex::new(ConPtyChildState {
                child: Some(child),
                pid,
                exit_code: None,
                io_pump,
            })),
        );
    env.conpty_child_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h_thread);
    env.recorder
        .record_hle_call("KERNEL32.dll", sym_name, HleCallDisposition::Handled);
    env.recorder.emit_event(
        SubsystemDomain::Hle,
        "hle.child_process_spawn",
        None,
        format!(
            "{sym_name} spawned sandboxed PE32+ {} (pid={pid}, depth={next_depth})",
            child_pe.display()
        ),
        BTreeMap::new(),
    );
    write_process_information(lp_process_information, h_process, h_thread, pid);
    set_last_error(ERROR_SUCCESS);
    1
}

pub(super) unsafe extern "win64" fn hle_connect_named_pipe(
    h_named_pipe: *mut c_void,
    lp_overlapped: *mut c_void,
) -> i32 {
    const ERROR_PIPE_CONNECTED: u32 = 535;
    if !lp_overlapped.is_null() {
        if let Some(env) = LinuxExecEnv::get_env() {
            let h = h_named_pipe as usize as u64;
            let pipe_opt = env
                .named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .cloned();
            if let Some(pipe) = pipe_opt {
                env.recorder.record_hle_call(
                    "KERNEL32.dll",
                    "ConnectNamedPipe",
                    HleCallDisposition::Handled,
                );
                let mut pending = pipe
                    .pending_connects
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let already_connected = pipe.client_connected.load(Ordering::Acquire)
                    || !pipe
                        .buffer
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .is_empty();
                if already_connected {
                    drop(pending);
                    al_hle::win64_os_ext::default_os_ext()
                        .godot_kernel32_final
                        .mark_pipe_connected(h);
                    // SAFETY: `lp_overlapped` is a caller-provided writable Win64 `OVERLAPPED`.
                    unsafe { complete_guest_overlapped(&env, h, lp_overlapped, 0) };
                    set_last_error(ERROR_PIPE_CONNECTED);
                    return 0;
                }
                // SAFETY: `lp_overlapped` is a caller-provided writable Win64 `OVERLAPPED`.
                unsafe {
                    let ov_u64 = lp_overlapped.cast::<u64>();
                    ptr::write_unaligned(ov_u64, u64::from(STATUS_PENDING_NT as u32));
                    ptr::write_unaligned(ov_u64.add(1), 0u64);
                }
                pending.push_back((h, lp_overlapped as usize));
                drop(pending);
                set_last_error(ERROR_IO_PENDING_ERR);
                return 0;
            }
        }
    }
    // SAFETY: forwards directly to the existing `ConnectNamedPipe` HLE handler.
    unsafe {
        al_hle::win64_os_ext::default_os_ext()
            .godot_kernel32_final
            .connect_named_pipe(h_named_pipe, lp_overlapped)
    }
}

pub(super) unsafe fn read_cstr_bounded(ptr_val: *const u8, max_bytes: usize) -> Option<String> {
    if ptr_val.is_null() || (ptr_val as usize) < 0x10000 {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_bytes {
        let b = unsafe { *ptr_val.add(i) };
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    None
}

pub(super) unsafe fn read_wstr_bounded(ptr_val: *const u16, max_units: usize) -> Option<String> {
    if ptr_val.is_null() || (ptr_val as usize) < 0x10000 {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let u = unsafe { *ptr_val.add(i) };
        if u == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(u);
    }
    None
}

pub(super) unsafe extern "win64" fn hle_create_process_a(
    lp_application_name: *const u8,
    lp_command_line: *mut u8,
    _lp_process_attributes: *mut c_void,
    _lp_thread_attributes: *mut c_void,
    _b_inherit_handles: i32,
    _dw_creation_flags: u32,
    _lp_environment: *mut c_void,
    lp_current_directory: *const u8,
    lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    let app_name = read_cstr_bounded(lp_application_name, MAX_CREATE_PROCESS_STR_LEN);
    let cmd_line = read_cstr_bounded(lp_command_line.cast_const(), MAX_CREATE_PROCESS_STR_LEN);
    if !lp_command_line.is_null() && (lp_command_line as usize) >= 0x10000 && cmd_line.is_none() {
        zero_process_information(lp_process_information);
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    let current_dir = read_cstr_bounded(lp_current_directory, MAX_CREATE_PROCESS_STR_LEN);
    spawn_sandboxed_win64_child(
        "CreateProcessA",
        app_name.as_deref(),
        cmd_line.as_deref(),
        current_dir.as_deref(),
        lp_startup_info,
        lp_process_information,
    )
}

pub(super) unsafe extern "win64" fn hle_create_process_w(
    lp_application_name: *const u16,
    lp_command_line: *mut u16,
    lp_process_attributes: *mut c_void,
    lp_thread_attributes: *mut c_void,
    b_inherit_handles: i32,
    dw_creation_flags: u32,
    lp_environment: *mut c_void,
    lp_current_directory: *const u16,
    lp_startup_info: *mut c_void,
    lp_process_information: *mut c_void,
) -> i32 {
    if startupinfoex_has_pseudoconsole(dw_creation_flags, lp_startup_info) {
        let conpty_fn: unsafe extern "win64" fn(
            *const u16,
            *mut u16,
            *mut c_void,
            *mut c_void,
            i32,
            u32,
            *mut c_void,
            *const u16,
            *mut c_void,
            *mut c_void,
        ) -> i32 = std::mem::transmute(
            al_hle::win64_os_ext::bgfx_wgpu_100::hle_create_process_w as *const () as usize,
        );
        return conpty_fn(
            lp_application_name,
            lp_command_line,
            lp_process_attributes,
            lp_thread_attributes,
            b_inherit_handles,
            dw_creation_flags,
            lp_environment,
            lp_current_directory,
            lp_startup_info,
            lp_process_information,
        );
    }
    let app_name = read_wstr_bounded(lp_application_name, MAX_CREATE_PROCESS_STR_LEN);
    let cmd_line = read_wstr_bounded(lp_command_line.cast_const(), MAX_CREATE_PROCESS_STR_LEN);
    if !lp_command_line.is_null() && (lp_command_line as usize) >= 0x10000 && cmd_line.is_none() {
        zero_process_information(lp_process_information);
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    let current_dir = read_wstr_bounded(lp_current_directory, MAX_CREATE_PROCESS_STR_LEN);
    spawn_sandboxed_win64_child(
        "CreateProcessW",
        app_name.as_deref(),
        cmd_line.as_deref(),
        current_dir.as_deref(),
        lp_startup_info,
        lp_process_information,
    )
}

unsafe fn read_object_attributes_root_and_name(
    object_attributes: *const c_void,
) -> (u64, Option<String>) {
    if object_attributes.is_null() {
        return (0, None);
    }
    let base = object_attributes.cast::<u8>();
    let root_dir = unsafe { ptr::read_unaligned(base.add(8).cast::<usize>()) } as u64;
    let obj_name_ptr = unsafe { ptr::read_unaligned(base.add(16).cast::<usize>()) } as *const u8;
    let name = read_unicode_string_opt(obj_name_ptr);
    (root_dir, name)
}

fn is_nt_cng_device_path(nt_path: &str) -> bool {
    let normalized = nt_path.replace('/', "\\").to_ascii_lowercase();
    normalized == r"\device\cng" || normalized == r"\device\ksecdd"
}

fn open_runtime_null_backed_handle(env: &LinuxExecEnv) -> Result<u64, u32> {
    let host_path = PathBuf::from("/dev/null");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&host_path)
        .map_err(|e| io_err_to_win32(&e))?;
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            h,
            Arc::new(Mutex::new(LinuxOpenFile {
                file,
                cursor: 0,
                host_path,
                delete_on_close: false,
                dir_enum: None,
            })),
        );
    Ok(h)
}

fn nt_object_path_to_win32(nt_path: &str) -> String {
    if let Some(rest) = nt_path.strip_prefix(r"\??\") {
        return rest.to_owned();
    }
    if let Some(rest) = nt_path.strip_prefix(r"\DosDevices\") {
        return rest.to_owned();
    }
    if let Some(rest) = nt_path.strip_prefix(r"\Device\NamedPipe\") {
        return format!(r"\\.\pipe\{rest}");
    }
    nt_path.to_owned()
}

pub(super) unsafe extern "win64" fn hle_nt_open_file(
    file_handle: *mut *mut c_void,
    desired_access: u32,
    object_attributes: *const c_void,
    io_status_block: *mut [u64; 2],
    _share_access: u32,
    _open_options: u32,
) -> i32 {
    const NT_OBJ_NAME_INVALID: i32 = 0xC000_0033u32 as i32;
    const NT_OBJ_NAME_NOT_FOUND: i32 = 0xC000_0034u32 as i32;
    const FILE_OPENED_INFO: u64 = 1;
    const FILE_WRITE_DATA_BIT: u32 = 0x0000_0002;

    if file_handle.is_null() || object_attributes.is_null() || io_status_block.is_null() {
        return STATUS_INVALID_PARAMETER_NT;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return STATUS_UNSUCCESSFUL_NT;
    };
    env.recorder
        .record_hle_call("ntdll.dll", "NtOpenFile", HleCallDisposition::Handled);
    unsafe { ptr::write_unaligned(file_handle, ptr::null_mut()) };

    let (root_dir, name_opt) = unsafe { read_object_attributes_root_and_name(object_attributes) };
    let name_trimmed = name_opt.as_deref().unwrap_or("");

    // Windows NT idiom for opening the client end of an anonymous pipe created via
    // `NtCreateNamedPipeFile(RootDirectory = \Device\NamedPipe\, ObjectName = NULL)`.
    if name_trimmed.is_empty() && root_dir != 0 && root_dir != u64::MAX {
        let pipe_opt = env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&root_dir)
            .cloned();
        if let Some(pipe) = pipe_opt {
            let client_h = env.next_handle.fetch_add(1, Ordering::Relaxed);
            if (pipe.is_anon || !pipe.is_server_handle(client_h))
                && (desired_access & (FILE_WRITE_DATA_BIT | 0x4000_0000 | 0x1000_0000)) != 0
            {
                pipe.add_writer_handle(client_h);
            }
            let connects: Vec<(u64, usize)> = {
                let mut pending = pipe
                    .pending_connects
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                pipe.client_connected.store(true, Ordering::Release);
                pending.drain(..).collect()
            };
            for (srv_h, ov_addr) in connects {
                if ov_addr != 0 {
                    // SAFETY: `ov_addr` was registered by an active overlapped `ConnectNamedPipe`.
                    unsafe { complete_guest_overlapped(&env, srv_h, ov_addr as *mut c_void, 0) };
                }
            }
            env.named_pipes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(client_h, pipe);
            unsafe {
                ptr::write_unaligned(file_handle, client_h as usize as *mut c_void);
                ptr::write_unaligned(
                    io_status_block,
                    [STATUS_SUCCESS as i64 as u64, FILE_OPENED_INFO],
                );
            }
            return STATUS_SUCCESS;
        }
        unsafe {
            ptr::write_unaligned(io_status_block, [NT_OBJ_NAME_INVALID as i64 as u64, 0]);
        }
        return NT_OBJ_NAME_INVALID;
    }

    if name_trimmed.is_empty() {
        unsafe {
            ptr::write_unaligned(io_status_block, [NT_OBJ_NAME_INVALID as i64 as u64, 0]);
        }
        return NT_OBJ_NAME_INVALID;
    }

    if name_trimmed.eq_ignore_ascii_case(r"\Device\Null") || is_nt_cng_device_path(name_trimmed) {
        match open_runtime_null_backed_handle(&env) {
            Ok(h) => {
                unsafe {
                    ptr::write_unaligned(file_handle, h as usize as *mut c_void);
                    ptr::write_unaligned(
                        io_status_block,
                        [STATUS_SUCCESS as i64 as u64, FILE_OPENED_INFO],
                    );
                }
                return STATUS_SUCCESS;
            }
            Err(_) => {
                unsafe {
                    ptr::write_unaligned(io_status_block, [NT_OBJ_NAME_NOT_FOUND as i64 as u64, 0]);
                }
                return NT_OBJ_NAME_NOT_FOUND;
            }
        }
    }

    if name_trimmed.eq_ignore_ascii_case(r"\Device\NamedPipe\")
        || name_trimmed.eq_ignore_ascii_case(r"\Device\NamedPipe")
    {
        let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
        env.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, Arc::new(LinuxPipeState::new_named()));
        unsafe {
            ptr::write_unaligned(file_handle, h as usize as *mut c_void);
            ptr::write_unaligned(
                io_status_block,
                [STATUS_SUCCESS as i64 as u64, FILE_OPENED_INFO],
            );
        }
        return STATUS_SUCCESS;
    }

    let win32_path = nt_object_path_to_win32(name_trimmed);
    match al_hook_open_existing_file(&win32_path, desired_access) {
        Ok(h) => {
            unsafe {
                ptr::write_unaligned(file_handle, h as usize as *mut c_void);
                ptr::write_unaligned(
                    io_status_block,
                    [STATUS_SUCCESS as i64 as u64, FILE_OPENED_INFO],
                );
            }
            STATUS_SUCCESS
        }
        Err(err) => {
            let status = match err {
                ERROR_ACCESS_DENIED => 0xC000_0022u32 as i32,
                ERROR_INVALID_PARAMETER => STATUS_INVALID_PARAMETER_NT,
                ERROR_PATH_NOT_FOUND => STATUS_OBJECT_PATH_NOT_FOUND_NT,
                _ => NT_OBJ_NAME_NOT_FOUND,
            };
            unsafe {
                ptr::write_unaligned(io_status_block, [status as i64 as u64, 0]);
            }
            status
        }
    }
}

pub(super) unsafe extern "win64" fn hle_nt_create_named_pipe_file(
    file_handle: *mut *mut c_void,
    desired_access: u32,
    object_attributes: *const c_void,
    io_status_block: *mut [u64; 2],
    _share_access: u32,
    _create_disposition: u32,
    _create_options: u32,
    _named_pipe_type: u32,
    _read_mode: u32,
    _completion_mode: u32,
    _maximum_instances: u32,
    _inbound_quota: u32,
    _outbound_quota: u32,
    _default_timeout: *const i64,
) -> i32 {
    const NT_OBJ_NAME_INVALID: i32 = 0xC000_0033u32 as i32;
    const FILE_CREATED_INFO: u64 = 2;
    const FILE_WRITE_DATA_BIT: u32 = 0x0000_0002;

    if file_handle.is_null() || object_attributes.is_null() || io_status_block.is_null() {
        return STATUS_INVALID_PARAMETER_NT;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return STATUS_UNSUCCESSFUL_NT;
    };
    env.recorder.record_hle_call(
        "ntdll.dll",
        "NtCreateNamedPipeFile",
        HleCallDisposition::Handled,
    );
    unsafe { ptr::write_unaligned(file_handle, ptr::null_mut()) };

    let (root_dir, name_opt) = unsafe { read_object_attributes_root_and_name(object_attributes) };
    let name_trimmed = name_opt.as_deref().unwrap_or("");

    if name_trimmed.is_empty() && root_dir != 0 && root_dir != u64::MAX {
        let server_h = env.next_handle.fetch_add(1, Ordering::Relaxed);
        let write_handles = if (desired_access & FILE_WRITE_DATA_BIT) != 0 {
            BTreeSet::from([server_h])
        } else {
            BTreeSet::new()
        };
        let had_client_writer = AtomicBool::new(!write_handles.is_empty());
        let pipe = Arc::new(LinuxPipeState {
            buffer: Mutex::new(VecDeque::new()),
            reply_buffer: Mutex::new(VecDeque::new()),
            is_anon: true,
            had_client_writer,
            client_connected: AtomicBool::new(false),
            write_handles: Mutex::new(write_handles),
            server_handles: Mutex::new(BTreeSet::new()),
            pending_reads: Mutex::new(VecDeque::new()),
            pending_connects: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        });
        env.named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(server_h, pipe);
        unsafe {
            ptr::write_unaligned(file_handle, server_h as usize as *mut c_void);
            ptr::write_unaligned(
                io_status_block,
                [STATUS_SUCCESS as i64 as u64, FILE_CREATED_INFO],
            );
        }
        return STATUS_SUCCESS;
    }

    if name_trimmed.is_empty() {
        unsafe {
            ptr::write_unaligned(io_status_block, [NT_OBJ_NAME_INVALID as i64 as u64, 0]);
        }
        return NT_OBJ_NAME_INVALID;
    }

    let pipe_name = nt_object_path_to_win32(name_trimmed);
    let Some(h) = al_hook_create_named_pipe(&pipe_name) else {
        unsafe {
            ptr::write_unaligned(io_status_block, [STATUS_UNSUCCESSFUL_NT as i64 as u64, 0]);
        }
        return STATUS_UNSUCCESSFUL_NT;
    };
    unsafe {
        ptr::write_unaligned(file_handle, h as usize as *mut c_void);
        ptr::write_unaligned(
            io_status_block,
            [STATUS_SUCCESS as i64 as u64, FILE_CREATED_INFO],
        );
    }
    STATUS_SUCCESS
}

pub(super) fn fill_child_process_basic_info(
    buf: &mut [u8],
    exit_status: u32,
    child_pid: u32,
    parent_pid: u32,
) -> bool {
    const PROCESS_BASIC_INFO_BYTES: usize = 48;
    if buf.len() < PROCESS_BASIC_INFO_BYTES {
        return false;
    }
    buf[..PROCESS_BASIC_INFO_BYTES].fill(0);
    buf[0..4].copy_from_slice(&(exit_status as i32).to_le_bytes());
    buf[32..40].copy_from_slice(&u64::from(child_pid).to_le_bytes());
    buf[40..48].copy_from_slice(&u64::from(parent_pid).to_le_bytes());
    true
}

pub(super) unsafe extern "win64" fn hle_nt_query_information_process(
    process_handle: *mut c_void,
    process_information_class: u32,
    process_information: *mut u8,
    process_information_length: u32,
    return_length: *mut u32,
) -> i32 {
    const PROCESS_BASIC_INFORMATION: u32 = 0;
    const PROCESS_BASIC_INFO_BYTES: usize = 48;
    const STATUS_INFO_LENGTH_MISMATCH_NT: i32 = 0xC000_0004u32 as i32;
    if process_information_class == PROCESS_BASIC_INFORMATION {
        if let Some(env) = LinuxExecEnv::get_env() {
            let h = process_handle as usize as u64;
            let entry = env
                .conpty_children
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .cloned();
            if let Some(child_arc) = entry {
                env.recorder.record_hle_call(
                    "ntdll.dll",
                    "NtQueryInformationProcess",
                    HleCallDisposition::Handled,
                );
                if !return_length.is_null() {
                    // SAFETY: caller supplied a writable return-length pointer.
                    unsafe { ptr::write_unaligned(return_length, PROCESS_BASIC_INFO_BYTES as u32) };
                }
                if process_information.is_null()
                    || (process_information as usize) < 0x10000
                    || (process_information_length as usize) < PROCESS_BASIC_INFO_BYTES
                {
                    return STATUS_INFO_LENGTH_MISMATCH_NT;
                }
                let (exit_code, child_pid) = {
                    let mut st = child_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (st.poll_exit_code(), st.pid)
                };
                let mut info = [0u8; PROCESS_BASIC_INFO_BYTES];
                let _ = fill_child_process_basic_info(
                    &mut info,
                    exit_code,
                    child_pid,
                    std::process::id(),
                );
                // SAFETY: validated non-null buffer with at least 48 bytes.
                unsafe {
                    ptr::copy_nonoverlapping(
                        info.as_ptr(),
                        process_information,
                        PROCESS_BASIC_INFO_BYTES,
                    );
                }
                return STATUS_SUCCESS;
            }
        }
    }
    let fallback: unsafe extern "win64" fn(*mut c_void, u32, *mut u8, u32, *mut u32) -> i32 = unsafe {
        std::mem::transmute(
            al_hle::win64_os_ext::cli_batch3_ext::hle_nt_query_information_process as *const ()
                as usize,
        )
    };
    unsafe {
        fallback(
            process_handle,
            process_information_class,
            process_information,
            process_information_length,
            return_length,
        )
    }
}

fn bw_hook_get_exit_code_process(h_process: usize) -> Option<u32> {
    let env = LinuxExecEnv::get_env()?;
    let h = h_process as u64;
    let entry = env
        .conpty_children
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .cloned()?;
    let code = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .poll_exit_code();
    Some(code)
}

pub(super) static LINUX_BGFX_WGPU_HOOKS: al_hle::win64_os_ext::bgfx_wgpu_100::BgfxWgpuRuntimeHooks =
    al_hle::win64_os_ext::bgfx_wgpu_100::BgfxWgpuRuntimeHooks {
        set_errno: crt_hook_set_errno,
        open_osfhandle: bw_hook_open_osfhandle,
        close_fd: bw_hook_close_fd,
        enum_modules: bw_hook_enum_modules,
        module_base_name: bw_hook_module_base_name,
        mapped_file_guest_path: bw_hook_mapped_file_guest_path,
        lookup_window_class: bw_hook_lookup_window_class,
        spawn_conpty_process: Some(bw_hook_spawn_conpty_process),
        get_exit_code_process: Some(bw_hook_get_exit_code_process),
    };

pub(super) struct LinuxBgfxWgpuHooksGuard;
impl Drop for LinuxBgfxWgpuHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::bgfx_wgpu_100::set_runtime_hooks(None);
    }
}

fn k32_b6_hook_query_file_times(handle: u64) -> Option<(u64, u64, u64)> {
    gb4_hook_query_open_file_info(handle)
        .map(|m| (m.created_100ns, m.accessed_100ns, m.modified_100ns))
}

fn k32_b6_hook_heap_alloc_size(ptr: *const c_void) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let allocs = env.heap_shard(ptr as usize);
    allocs
        .get(&(ptr as usize))
        .map(|entry| entry.requested_size)
}

fn k32_b6_hook_current_thread_id() -> u32 {
    GuestTeb::current_thread_id()
}

fn k32_b6_hook_current_process_id() -> u32 {
    std::process::id()
}

pub(super) static LINUX_GODOT_KERNEL32_BATCH6_HOOKS:
    al_hle::win64_os_ext::godot_kernel32_batch6::GodotKernel32Batch6RuntimeHooks =
    al_hle::win64_os_ext::godot_kernel32_batch6::GodotKernel32Batch6RuntimeHooks {
        query_file_times: k32_b6_hook_query_file_times,
        heap_alloc_size: k32_b6_hook_heap_alloc_size,
        current_thread_id: k32_b6_hook_current_thread_id,
        current_process_id: k32_b6_hook_current_process_id,
    };

pub(super) struct LinuxGodotKernel32Batch6HooksGuard;
impl Drop for LinuxGodotKernel32Batch6HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_kernel32_batch6::set_runtime_hooks(None);
    }
}

pub(super) static LINUX_GODOT_USER32_BATCH6_HOOKS:
    al_hle::win64_os_ext::godot_user32_batch6::GodotUser32Batch6RuntimeHooks =
    al_hle::win64_os_ext::godot_user32_batch6::GodotUser32Batch6RuntimeHooks {
        current_thread_id: GuestTeb::current_thread_id,
    };

pub(super) struct LinuxGodotUser32Batch6HooksGuard;
impl Drop for LinuxGodotUser32Batch6HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_user32_batch6::set_runtime_hooks(None);
    }
}

fn k32_final_hook_peek_pipe(handle: u64, out: Option<&mut [u8]>) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let pipe = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&handle)
        .cloned()?;
    let buf = pipe
        .read_buf_for(handle)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let avail = buf.len();
    if let Some(dst) = out {
        for (slot, &b) in dst.iter_mut().zip(buf.iter()) {
            *slot = b;
        }
    }
    Some(avail)
}

fn k32_final_hook_is_open_file_or_device_handle(handle: u64) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    matches!(
        handle,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) || env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&handle)
        || env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
}

fn k32_final_hook_complete_overlapped(
    file_handle: u64,
    overlapped: *mut c_void,
    status: u64,
    bytes: u32,
) {
    if let Some(env) = LinuxExecEnv::get_env() {
        // SAFETY: `overlapped` is a validated guest `OVERLAPPED` pointer.
        unsafe {
            complete_guest_overlapped_status(&env, file_handle, overlapped, status, bytes);
        }
    }
}

fn k32_final_hook_module_file_name(h_module: *mut c_void) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    module_file_name_str(&env, h_module)
}

fn k32_final_hook_module_info(h_module: *mut c_void) -> Option<(usize, u32, usize)> {
    let env = LinuxExecEnv::get_env()?;
    let h = h_module as usize as u64;
    if h_module.is_null() || h == env.guest_base {
        return Some((
            env.guest_base as usize,
            env.guest_size as u32,
            env.guest_entry_va as usize,
        ));
    }
    if let Some(info) = env
        .loaded_guest_modules
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h)
        .map(|m| {
            (
                m.base_addr as usize,
                m.image_size as u32,
                m.entry_point_addr.unwrap_or(m.base_addr) as usize,
            )
        })
    {
        return Some(info);
    }
    let has_syn = env
        .hmod_to_canonical
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h);
    has_syn.then_some((h as usize, 0x10000, h as usize))
}

fn k32_final_hook_is_known_thread_handle(handle: u64) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    env.threading.thread_win_tid(handle).is_some()
        || env
            .terminated_thread_exit_codes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
}

fn k32_final_hook_terminate_thread(handle: u64, exit_code: u32) -> Result<bool, u32> {
    let Some(env) = LinuxExecEnv::get_env() else {
        return Err(ERROR_INVALID_HANDLE);
    };
    let cur_tid = GuestTeb::current_thread_id();
    let is_self =
        handle == ((!1usize) as u64) || env.threading.thread_win_tid(handle) == Some(cur_tid);
    if is_self {
        GuestThreadGuard::stop_main_thread_output();
        if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
            env.run_all_tls_thread_detach();
        }
        drop(env);
        // SAFETY: Unwinds current guest thread cleanly via its exit guard.
        unsafe { exit_current_guest_thread(exit_code) }
    }
    if env.threading.thread_win_tid(handle).is_none() {
        return Err(ERROR_INVALID_HANDLE);
    }
    if let Some(gate) = env
        .suspended_threads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&handle)
    {
        let mut paused = gate
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *paused = false;
        gate.1.notify_all();
    }
    env.terminated_thread_exit_codes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, exit_code);
    Ok(true)
}

fn k32_final_hook_process_handle_thread_counts() -> (u32, u32) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return (1, 1);
    };
    let files = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let pipes = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let finds = env
        .find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let maps = env
        .file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len();
    let workers = *env
        .active_workers
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let handle_count = (files + pipes + finds + maps + 3).min(u32::MAX as usize) as u32;
    let thread_count = (1 + workers).min(u32::MAX as usize) as u32;
    (handle_count, thread_count)
}

fn k32_final_hook_search_exe_dir() -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let full = module_file_name_str(&env, ptr::null_mut())?;
    let dir = full.rsplit_once(['\\', '/']).map_or("T:\\", |(d, _)| d);
    Some(if dir.is_empty() {
        "T:\\".to_owned()
    } else {
        dir.to_owned()
    })
}

pub(super) static LINUX_GODOT_KERNEL32_FINAL_HOOKS:
    al_hle::win64_os_ext::godot_kernel32_final::GodotKernel32FinalRuntimeHooks =
    al_hle::win64_os_ext::godot_kernel32_final::GodotKernel32FinalRuntimeHooks {
        is_open_pipe_handle: gb3_hook_is_open_pipe_handle,
        peek_pipe: k32_final_hook_peek_pipe,
        is_open_file_or_device_handle: k32_final_hook_is_open_file_or_device_handle,
        complete_overlapped: k32_final_hook_complete_overlapped,
        module_file_name: k32_final_hook_module_file_name,
        module_info: k32_final_hook_module_info,
        is_known_thread_handle: k32_final_hook_is_known_thread_handle,
        terminate_thread: k32_final_hook_terminate_thread,
        process_handle_thread_counts: k32_final_hook_process_handle_thread_counts,
        search_exe_dir: k32_final_hook_search_exe_dir,
    };

pub(super) struct LinuxGodotKernel32FinalHooksGuard;
impl Drop for LinuxGodotKernel32FinalHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_kernel32_final::set_runtime_hooks(None);
    }
}

fn gfinal_hook_get_errno() -> i32 {
    LinuxExecEnv::get_env().map_or(0, |env| *env.crt_data.errno_val)
}

fn gfinal_hook_open_fd_flags(raw_path: &str, oflag: i32, _pmode: i32) -> Result<i32, i32> {
    let env = LinuxExecEnv::get_env().ok_or(22)?;
    let norm = strip_win32_device_prefix(raw_path.trim());
    if norm.eq_ignore_ascii_case("CONOUT$") {
        return Ok(1);
    }
    if norm.eq_ignore_ascii_case("CONERR$") {
        return Ok(2);
    }
    if norm.eq_ignore_ascii_case("CONIN$") {
        return Ok(0);
    }
    let acc = oflag & 0x0003;
    if acc == 0x0003 {
        return Err(22);
    }
    let read = acc != 0x0001;
    let write = acc == 0x0001 || acc == 0x0002;
    let append = (oflag & 0x0008) != 0;
    let creat = (oflag & 0x0100) != 0;
    let trunc = (oflag & 0x0200) != 0;
    let excl = (oflag & 0x0400) != 0;
    let delete_on_close = (oflag & 0x0040) != 0;

    let mut opts = OpenOptions::new();
    opts.read(read).write(write || append);
    if append {
        opts.append(true);
    }
    if creat && excl {
        opts.create_new(true);
    } else if creat {
        opts.create(true);
    }
    if trunc && write {
        opts.truncate(true);
    }
    let host_path = if is_nul_device_name(norm) {
        PathBuf::from("/dev/null")
    } else {
        resolve_linux_path(&env, raw_path)
    };
    let mut file = opts.open(&host_path).map_err(|err| match err.kind() {
        std::io::ErrorKind::NotFound => 2,
        std::io::ErrorKind::PermissionDenied => 13,
        std::io::ErrorKind::AlreadyExists => 17,
        _ => 22,
    })?;
    let init_cursor = if append {
        file.seek(SeekFrom::End(0)).unwrap_or(0)
    } else {
        0
    };
    let win_handle = env.next_handle.fetch_add(1, Ordering::Relaxed);
    let open_arc = Arc::new(Mutex::new(LinuxOpenFile {
        file,
        cursor: init_cursor,
        host_path,
        delete_on_close,
        dir_enum: None,
    }));
    env.files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(win_handle, Arc::clone(&open_arc));
    let fd = env.next_crt_fd.fetch_add(1, Ordering::Relaxed);
    env.crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            fd,
            CrtFdEntry {
                file: open_arc,
                win_handle,
            },
        );
    Ok(fd)
}

fn gfinal_hook_chsize_fd(fd: i32, size: i32) -> Result<(), i32> {
    if size < 0 {
        return Err(22);
    }
    let env = LinuxExecEnv::get_env().ok_or(9)?;
    let file_arc = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
        .ok_or(9)?;
    let g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    g.file.set_len(size as u64).map_err(|_| 22)
}

fn gfinal_hook_fstat_fd(
    fd: i32,
) -> Result<al_hle::win64_os_ext::godot_msvcrt_gdi_final::CrtStat32, i32> {
    let env = LinuxExecEnv::get_env().ok_or(9)?;
    let file_arc = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file))
        .ok_or(9)?;
    let g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let meta = g.file.metadata().map_err(|_| 9)?;
    let st_mode = if meta.is_dir() { 0o040755 } else { 0o100644 };
    let to_i32_ts = |t: Result<SystemTime, std::io::Error>| -> i32 {
        system_time_to_unix_secs(t).clamp(0, i64::from(i32::MAX)) as i32
    };
    Ok(al_hle::win64_os_ext::godot_msvcrt_gdi_final::CrtStat32 {
        st_dev: 0,
        st_ino: 0,
        st_mode,
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        _pad0: 0,
        st_rdev: 0,
        st_size: meta.len().min(i32::MAX as u64) as i32,
        st_atime: to_i32_ts(meta.accessed()),
        st_mtime: to_i32_ts(meta.modified()),
        st_ctime: to_i32_ts(meta.created().or_else(|_| meta.modified())),
    })
}

fn gfinal_hook_stream_rewind(stream: *mut c_void) -> Result<(), i32> {
    crt_hook_stream_seek(stream, 0, 0)?;
    if let Some(env) = LinuxExecEnv::get_env() {
        if let Some(st) = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&(stream as usize))
        {
            st.err = false;
            st.eof = false;
        }
    }
    Ok(())
}

fn gfinal_hook_stream_exists(stream: *mut c_void) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    crt_stream_std_fd(&env, stream).is_some()
        || env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&(stream as usize))
}

fn gfinal_hook_stream_write(stream: *mut c_void, bytes: &[u8]) -> bool {
    // SAFETY: `write_crt_stream` validates `stream` against `env.crt_streams` and stdio slots.
    unsafe { write_crt_stream(stream, bytes) }
}

fn gfinal_hook_assert_abort(_msg: &str, _file: &str, _line: u32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("msvcrt.dll", "_assert", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, 3, "crt_assert");
    }
    // SAFETY: `_assert` was invoked on an active guest thread and terminates guest execution cleanly.
    unsafe { exit_current_guest_thread(3) }
}

fn gfinal_hook_winsock_getaddrinfo(
    node: Option<&str>,
    service: Option<&str>,
    af_hint: i32,
    sock_type_hint: i32,
) -> Result<Vec<al_hle::SandboxAddrInfo>, i32> {
    let env = LinuxExecEnv::get_env().ok_or(WSAEINVAL)?;
    env.winsock
        .getaddrinfo(node, service, af_hint, sock_type_hint, &env.recorder)
}

pub(super) static LINUX_GODOT_MSVCRT_GDI_FINAL_HOOKS:
    al_hle::win64_os_ext::godot_msvcrt_gdi_final::GodotMsvcrtGdiFinalRuntimeHooks =
    al_hle::win64_os_ext::godot_msvcrt_gdi_final::GodotMsvcrtGdiFinalRuntimeHooks {
        set_errno: crt_hook_set_errno,
        get_errno: gfinal_hook_get_errno,
        open_fd_flags: gfinal_hook_open_fd_flags,
        fopen_path: crt_hook_fopen_path,
        chsize_fd: gfinal_hook_chsize_fd,
        fstat_fd: gfinal_hook_fstat_fd,
        resolve_host_path: crt_hook_resolve_host_path,
        stream_rewind: gfinal_hook_stream_rewind,
        stream_exists: gfinal_hook_stream_exists,
        stream_write: gfinal_hook_stream_write,
        assert_abort: gfinal_hook_assert_abort,
        winsock_getaddrinfo: gfinal_hook_winsock_getaddrinfo,
        winsock_set_last_error: gb4_hook_winsock_set_last_error,
    };

pub(super) struct LinuxGodotMsvcrtGdiFinalHooksGuard;
impl Drop for LinuxGodotMsvcrtGdiFinalHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_msvcrt_gdi_final::set_runtime_hooks(None);
    }
}

fn gu_am_hook_tracked_hwnds() -> Vec<u64> {
    LinuxExecEnv::get_env().map_or_else(Vec::new, |env| {
        env.tracked_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    })
}

fn gu_am_hook_is_dirty_paint(hwnd: u64) -> bool {
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&hwnd)
    })
}

pub(super) static LINUX_GODOT_USER32_FINAL_A_M_HOOKS:
    al_hle::win64_os_ext::godot_user32_final_a_m::GodotUser32FinalAMRuntimeHooks =
    al_hle::win64_os_ext::godot_user32_final_a_m::GodotUser32FinalAMRuntimeHooks {
        current_thread_id: GuestTeb::current_thread_id,
        current_process_id: std::process::id,
        tracked_hwnds: gu_am_hook_tracked_hwnds,
        is_dirty_paint: gu_am_hook_is_dirty_paint,
    };

pub(super) struct LinuxGodotUser32FinalAMHooksGuard;
impl Drop for LinuxGodotUser32FinalAMHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_user32_final_a_m::set_runtime_hooks(None);
    }
}

pub(super) static LINUX_GODOT_USER32_FINAL_N_Z_HOOKS:
    al_hle::win64_os_ext::godot_user32_final_n_z::GodotUser32FinalNZRuntimeHooks =
    al_hle::win64_os_ext::godot_user32_final_n_z::GodotUser32FinalNZRuntimeHooks {
        current_thread_id: GuestTeb::current_thread_id,
    };

pub(super) struct LinuxGodotUser32FinalNZHooksGuard;
impl Drop for LinuxGodotUser32FinalNZHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::godot_user32_final_n_z::set_runtime_hooks(None);
    }
}

fn srw_hook_set_end_of_file(h_file: *mut c_void) -> Result<(), u32> {
    let Some(env) = LinuxExecEnv::get_env() else {
        return Err(ERROR_INVALID_HANDLE);
    };
    let entry = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_file as usize as u64))
        .cloned();
    let Some(entry) = entry else {
        return Err(ERROR_INVALID_HANDLE);
    };
    let guard = entry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .file
        .set_len(guard.cursor)
        .map_err(|err| io_err_to_win32(&err))
}

fn srw_hook_is_console_input_handle(h: *mut c_void) -> bool {
    (h as usize as u64) == STD_INPUT_SENTINEL
}

fn srw_hook_pc_to_image_base(pc: usize) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let a = pc as u64;
    if a >= env.guest_base && a < env.guest_base.saturating_add(env.guest_size) {
        return Some(env.guest_base as usize);
    }
    {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for m in mods.values() {
            if a >= m.base_addr && a < m.base_addr.saturating_add(m.image_size) {
                return Some(m.base_addr as usize);
            }
        }
    }
    let hmods = env
        .hmod_to_canonical
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &base in hmods.keys() {
        if a >= base && a < base.saturating_add(0x10000) {
            return Some(base as usize);
        }
    }
    None
}

fn srw_hook_free_library_and_exit_thread(h_module: *mut c_void, exit_code: u32) -> ! {
    GuestThreadGuard::stop_main_thread_output();
    // SAFETY: `hle_free_library` validates `h_module` against `loaded_guest_modules`.
    unsafe {
        let _ = hle_free_library(h_module);
    }
    if let Some(env) = LinuxExecEnv::get_env() {
        if !THREAD_DETACH_RAN.with(|c| c.replace(true)) {
            env.run_all_tls_thread_detach();
        }
        drop(env);
    }
    // SAFETY: Unwinds current guest thread cleanly via its exit guard.
    unsafe { exit_current_guest_thread(exit_code) }
}

fn srw_hook_unhandled_exception_filter(_exc_info: *const c_void) -> Option<i32> {
    Some(1)
}

fn srw_hook_lookup_window_class(key: Result<&str, u16>) -> Option<(u16, usize)> {
    bw_hook_lookup_window_class(key).map(|m| (m.atom, m.wndproc))
}

fn srw_hook_is_known_window(hwnd: u64) -> bool {
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.windows.window_state(hwnd).is_some()
            || env
                .tracked_hwnds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&hwnd)
    })
}

fn srw_hook_clear_dirty_paint(hwnd: u64) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
    }
}

fn srw_hook_has_pending_messages() -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    if !env
        .dirty_paint_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_empty()
    {
        return true;
    }
    let hwnds = env
        .tracked_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    hwnds.into_iter().any(|h| {
        env.windows
            .window_state(h)
            .is_some_and(|ws| ws.pending_messages > 0)
    })
}

pub(super) static LINUX_SDL3_RAYLIB_WGPU_HOOKS:
    al_hle::win64_os_ext::sdl3_raylib_wgpu::Sdl3RaylibWgpuRuntimeHooks =
    al_hle::win64_os_ext::sdl3_raylib_wgpu::Sdl3RaylibWgpuRuntimeHooks {
        set_end_of_file: srw_hook_set_end_of_file,
        is_console_input_handle: srw_hook_is_console_input_handle,
        pc_to_image_base: srw_hook_pc_to_image_base,
        free_library_and_exit_thread: srw_hook_free_library_and_exit_thread,
        unhandled_exception_filter: srw_hook_unhandled_exception_filter,
        lookup_window_class: srw_hook_lookup_window_class,
        is_known_window: srw_hook_is_known_window,
        clear_dirty_paint: srw_hook_clear_dirty_paint,
        has_pending_messages: srw_hook_has_pending_messages,
    };

pub(super) struct LinuxSdl3RaylibWgpuHooksGuard;
impl Drop for LinuxSdl3RaylibWgpuHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::sdl3_raylib_wgpu::set_parent_hook(None);
        al_hle::win64_os_ext::sdl3_raylib_wgpu::set_runtime_hooks(None);
    }
}

fn al_hook_window_class_name(hwnd: u64) -> Option<String> {
    LinuxExecEnv::get_env()
        .and_then(|env| env.windows.window_state(hwnd))
        .map(|ws| ws.class_name)
}

fn al_hook_set_dirty_paint(hwnd: u64) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.dirty_paint_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd);
    }
}

fn al_hook_write_file(
    h_file: *mut c_void,
    buf: *const u8,
    bytes_to_write: u32,
    bytes_written: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    // SAFETY: Caller supplies Win64 `WriteFile` guest buffers validated by `alacritty_ext`.
    unsafe { hle_write_file(h_file, buf, bytes_to_write, bytes_written, overlapped) }
}

fn al_hook_open_existing_file(win32_path: &str, desired_access: u32) -> Result<u64, u32> {
    let Some(env) = LinuxExecEnv::get_env() else {
        return Err(ERROR_INVALID_HANDLE);
    };
    let h = create_file_common(
        &env,
        win32_path,
        desired_access,
        3, // OPEN_EXISTING
        "NtOpenFile",
    );
    if h == INVALID_HANDLE_VAL {
        Err(get_last_error())
    } else {
        Ok(h as usize as u64)
    }
}

pub(super) fn al_hook_create_named_pipe(pipe_name: &str) -> Option<u64> {
    let env = LinuxExecEnv::get_env()?;
    let key = canonicalize_pipe_name(pipe_name)
        .unwrap_or_else(|| pipe_name.replace('/', "\\").to_ascii_lowercase());
    let pipe = {
        let mut by_name = env
            .named_pipe_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            by_name
                .entry(key)
                .or_insert_with(|| Arc::new(LinuxPipeState::new_named())),
        )
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    pipe.server_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h);
    env.named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, pipe);
    Some(h)
}

fn al_hook_start_conpty_bridge(
    hpcon: usize,
    h_input: usize,
    h_output: usize,
    pty: Arc<al_hle::win64_os_ext::conpty_linux::LinuxPty>,
) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    let (in_pipe, out_pipe) = {
        let pipes = env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            pipes.get(&(h_input as u64)).cloned(),
            pipes.get(&(h_output as u64)).cloned(),
        )
    };
    let out_writer_token = env.next_handle.fetch_add(1, Ordering::Relaxed);
    if let Some(ref out_p) = out_pipe {
        out_p
            .write_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(out_writer_token);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    if let Some(ref in_p) = in_pipe {
        let in_p_c = Arc::clone(in_p);
        let pty_c = Arc::clone(&pty);
        let stop_c = Arc::clone(&stop);
        if let Ok(th) = std::thread::Builder::new()
            .name("al-conpty-in".to_owned())
            .spawn(move || {
                let mut scratch = Vec::new();
                while !stop_c.load(Ordering::Acquire) {
                    {
                        let mut guard = in_p_c
                            .buffer
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if guard.is_empty() {
                            let writers_empty = in_p_c.is_anon
                                && in_p_c
                                    .write_handles
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .is_empty();
                            if writers_empty {
                                break;
                            }
                            let (next, _) = in_p_c
                                .cv
                                .wait_timeout(guard, Duration::from_millis(50))
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard = next;
                        }
                        if !guard.is_empty() {
                            scratch.extend(guard.drain(..));
                        }
                    }
                    if !scratch.is_empty() {
                        let mut offset = 0usize;
                        while offset < scratch.len() && !stop_c.load(Ordering::Acquire) {
                            match pty_c.write_master(&scratch[offset..]) {
                                Ok(0) | Err(_) => {
                                    stop_c.store(true, Ordering::Release);
                                    break;
                                }
                                Ok(n) => offset += n,
                            }
                        }
                        scratch.clear();
                    }
                }
            })
        {
            threads.push(th);
        }
    }
    if let Some(ref out_p) = out_pipe {
        let out_p_c = Arc::clone(out_p);
        let pty_c = Arc::clone(&pty);
        let stop_c = Arc::clone(&stop);
        let env_weak = Arc::downgrade(&env);
        if let Ok(th) = std::thread::Builder::new()
            .name("al-conpty-out".to_owned())
            .spawn(move || {
                let mut buf = [0u8; 4096];
                while !stop_c.load(Ordering::Acquire) {
                    match pty_c.poll_readable(50) {
                        Ok(false) => continue,
                        Ok(true) => match pty_c.read_master(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                let mut guard = out_p_c
                                    .buffer
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                guard.extend(&buf[..n]);
                                drop(guard);
                                if let Some(env_up) = env_weak.upgrade() {
                                    drain_pending_pipe_reads(&env_up, &out_p_c);
                                }
                                out_p_c.cv.notify_all();
                            }
                        },
                        Err(_) => break,
                    }
                }
                out_p_c
                    .write_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&out_writer_token);
                if let Some(env_up) = env_weak.upgrade() {
                    drain_pending_pipe_reads(&env_up, &out_p_c);
                }
                out_p_c.cv.notify_all();
            })
        {
            threads.push(th);
        }
    }
    env.conpty_bridges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            hpcon,
            ConPtyBridgeState {
                stop,
                in_pipe,
                out_pipe,
                out_writer_token,
                pty,
                threads,
            },
        );
}

fn al_hook_stop_conpty_bridge(hpcon: usize) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    let removed = env
        .conpty_bridges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hpcon);
    if let Some(mut bridge) = removed {
        bridge.shutdown();
    }
}

pub(super) static LINUX_ALACRITTY_EXT_HOOKS:
    al_hle::win64_os_ext::alacritty_ext::AlacrittyExtRuntimeHooks =
    al_hle::win64_os_ext::alacritty_ext::AlacrittyExtRuntimeHooks {
        is_known_window: srw_hook_is_known_window,
        window_class_name: al_hook_window_class_name,
        set_dirty_paint: al_hook_set_dirty_paint,
        clear_dirty_paint: srw_hook_clear_dirty_paint,
        write_file: al_hook_write_file,
        get_last_error,
        open_existing_file: al_hook_open_existing_file,
        create_named_pipe: al_hook_create_named_pipe,
        start_conpty_bridge: Some(al_hook_start_conpty_bridge),
        stop_conpty_bridge: Some(al_hook_stop_conpty_bridge),
    };

pub(super) struct LinuxAlacrittyExtHooksGuard;
impl Drop for LinuxAlacrittyExtHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::alacritty_ext::set_runtime_hooks(None);
    }
}

fn ucrt_hook_get_environ_ptr() -> *mut *const *const u8 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.environ).cast_mut()
    })
}

fn ucrt_hook_get_wenviron_ptr() -> *mut *const *const u16 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.wenviron).cast_mut()
    })
}

fn ucrt_hook_get_daylight_ptr() -> *mut i32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.daylight).cast_mut()
    })
}

fn ucrt_hook_get_timezone_ptr() -> *mut i32 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| {
        (&raw const *e.crt_data.timezone).cast_mut()
    })
}

fn ucrt_hook_get_tzname_ptr() -> *mut *const u8 {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |e| e.crt_data.tzname.as_ptr().cast_mut())
}

fn ucrt_hook_clearerr_stream(stream: *mut c_void) {
    let Some(env) = LinuxExecEnv::get_env() else {
        return;
    };
    if crt_stream_std_fd(&env, stream) == Some(0) {
        let mut st = env
            .crt_stdin
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.eof = false;
        st.err = false;
        return;
    }
    if let Some(st) = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_mut(&(stream as usize))
    {
        st.eof = false;
        st.err = false;
    };
}

fn ucrt_hook_is_valid_fd(fd: i32) -> bool {
    if matches!(fd, 0..=2) {
        return true;
    }
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&fd)
    })
}

fn ucrt_hook_take_signal_handler(sig: i32) -> Option<usize> {
    let env = LinuxExecEnv::get_env()?;
    let prev = env
        .guest_signal_handlers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(sig, 0);
    prev
}

fn ucrt_hook_exit_on_signal(code: u32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder
            .record_hle_call("ucrtbase.dll", "raise", HleCallDisposition::Handled);
        LinuxExecEnv::record_exit_and_clean_env(env, code, "crt_raise");
    }
    // SAFETY: Terminates active guest thread cleanly after uncaught fatal signal.
    unsafe { exit_current_guest_thread(code) }
}

pub(super) static LINUX_UCRT_CLI_HOOKS: al_hle::win64_os_ext::ucrt_cli_ext::UcrtCliRuntimeHooks =
    al_hle::win64_os_ext::ucrt_cli_ext::UcrtCliRuntimeHooks {
        get_environ_ptr: ucrt_hook_get_environ_ptr,
        get_wenviron_ptr: ucrt_hook_get_wenviron_ptr,
        get_daylight_ptr: ucrt_hook_get_daylight_ptr,
        get_timezone_ptr: ucrt_hook_get_timezone_ptr,
        get_tzname_ptr: ucrt_hook_get_tzname_ptr,
        write_crt_stream: gfinal_hook_stream_write,
        clearerr_stream: ucrt_hook_clearerr_stream,
        is_valid_fd: ucrt_hook_is_valid_fd,
        resolve_host_path: crt_hook_resolve_host_path,
        getcwd_w: crt_hook_getcwd_w,
        crt_malloc: crt_hook_malloc,
        set_errno: crt_hook_set_errno,
        set_last_error,
        take_signal_handler: ucrt_hook_take_signal_handler,
        exit_on_signal: ucrt_hook_exit_on_signal,
    };

pub(super) struct LinuxUcrtCliHooksGuard;
impl Drop for LinuxUcrtCliHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::ucrt_cli_ext::set_runtime_hooks(None);
    }
}

fn cli_hook_local_alloc(bytes: usize) -> *mut u8 {
    unsafe { hle_local_alloc(0x0040, bytes).cast::<u8>() }
}

fn cli_hook_exit_if_process_exiting() {
    let exited_code = LinuxExecEnv::get_env().and_then(|env| process_exit_code_if_exited(&env));
    if let Some(code) = exited_code {
        // SAFETY: Invoked from `hle_ws2_wsa_poll` only after dropping all Rust locks and buffers.
        unsafe { exit_current_guest_thread(code) }
    }
}

pub(super) static LINUX_CLI_BATCH_EXT_HOOKS:
    al_hle::win64_os_ext::cli_batch_ext::CliBatchRuntimeHooks =
    al_hle::win64_os_ext::cli_batch_ext::CliBatchRuntimeHooks {
        alloc_local: cli_hook_local_alloc,
        exit_if_process_exiting: Some(cli_hook_exit_if_process_exiting),
    };

pub(super) fn uv_hook_open_file_handle(
    raw: &str,
    desired_access: u32,
    win32_disp: u32,
) -> Result<usize, u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_ACCESS_DENIED)?;
    if is_nt_cng_device_path(raw) {
        return open_runtime_null_backed_handle(&env).map(|h| h as usize);
    }
    let h = create_file_common(&env, raw, desired_access, win32_disp, "NtCreateFile");
    if h == INVALID_HANDLE_VAL {
        return Err(unsafe { hle_get_last_error() });
    }
    Ok(h as usize)
}

fn uv_hook_open_afd_handle() -> Result<usize, u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_ACCESS_DENIED)?;
    open_runtime_null_backed_handle(&env).map(|h| h as usize)
}

pub(super) fn uv_hook_is_known_file_handle(h: usize) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    let h_u64 = h as u64;
    env.files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&h_u64)
        || env
            .named_pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&h_u64)
}

fn uv_hook_file_lock_key(h: usize) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let h_u64 = h as u64;
    let file = env
        .files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h_u64)
        .cloned()?;
    let guard = file
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(guard.host_path.to_string_lossy().into_owned())
}

fn uv_hook_cancel_io_ex(h: usize, overlapped: *const c_void) -> Result<(), u32> {
    let ok = unsafe { hle_cancel_io_ex(h as *mut c_void, overlapped) };
    if ok != 0 {
        Ok(())
    } else {
        Err(unsafe { hle_get_last_error() })
    }
}

fn uv_hook_send_message_w(hwnd: *mut c_void, msg: u32, wparam: u64, lparam: i64) -> isize {
    unsafe { hle_send_message_w(hwnd, msg, wparam, lparam) }
}

fn uv_hook_post_iocp_completion(sock: usize, overlapped: *mut c_void, nt_status: u64, bytes: u32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        // SAFETY: `overlapped` points to a guest `OVERLAPPED` structure registered by Winsock.
        unsafe {
            complete_guest_overlapped_status(&env, sock as u64, overlapped, nt_status, bytes);
        }
    }
}

pub(super) static LINUX_UV_EXT_HOOKS: al_hle::win64_os_ext::uv_ext::UvExtRuntimeHooks =
    al_hle::win64_os_ext::uv_ext::UvExtRuntimeHooks {
        resolve_host_path: crt_hook_resolve_host_path,
        open_file_handle: uv_hook_open_file_handle,
        open_afd_handle: uv_hook_open_afd_handle,
        is_known_file_handle: uv_hook_is_known_file_handle,
        file_lock_key: uv_hook_file_lock_key,
        cancel_io_ex: uv_hook_cancel_io_ex,
        send_message_w: uv_hook_send_message_w,
        set_last_error,
        post_iocp_completion: uv_hook_post_iocp_completion,
    };

pub(super) struct LinuxUvExtHooksGuard;
impl Drop for LinuxUvExtHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::uv_ext::set_runtime_hooks(None);
    }
}

fn cli2_hook_create_waitable_timer_a(manual_reset: bool) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let flags = u32::from(manual_reset);
    let h = env.threading.create_waitable_timer_ex(flags, &env.recorder);
    h as usize as *mut c_void
}

fn cli2_hook_exit_fail_fast(code: u32) -> ! {
    if let Some(env) = LinuxExecEnv::get_env() {
        LinuxExecEnv::record_exit_and_clean_env(env, code, "RaiseFailFastException");
    }
    // SAFETY: Terminates active guest thread cleanly after fail-fast exception.
    unsafe { exit_current_guest_thread(code) }
}

fn cli2_hook_read_stdin_byte() -> i32 {
    let mut byte = [0u8; 1];
    match std::io::stdin().read(&mut byte) {
        Ok(1) => i32::from(byte[0]),
        _ => -1,
    }
}

fn cli2_hook_get_current_peb() -> *mut c_void {
    LinuxExecEnv::get_env().map_or(ptr::null_mut(), |env| {
        env.peb.address() as usize as *mut c_void
    })
}

fn cli2_hook_is_valid_toolhelp_snapshot(h: usize) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let snaps = env
        .toolhelp_snapshots
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !snaps.contains_key(&(h as u64)) {
        return None;
    }
    let name = Path::new(&env.guest_exe_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("guest.exe")
        .to_owned();
    Some(name)
}

pub(super) static LINUX_CLI_BATCH2_EXT_HOOKS:
    al_hle::win64_os_ext::cli_batch2_ext::CliBatch2RuntimeHooks =
    al_hle::win64_os_ext::cli_batch2_ext::CliBatch2RuntimeHooks {
        resolve_host_path: crt_hook_resolve_host_path,
        set_errno: crt_hook_set_errno,
        set_last_error,
        create_waitable_timer_a: cli2_hook_create_waitable_timer_a,
        exit_fail_fast: cli2_hook_exit_fail_fast,
        read_stdin_byte: cli2_hook_read_stdin_byte,
        get_current_peb: cli2_hook_get_current_peb,
        is_valid_toolhelp_snapshot: cli2_hook_is_valid_toolhelp_snapshot,
    };

pub(super) struct LinuxCliBatch2ExtHooksGuard;
impl Drop for LinuxCliBatch2ExtHooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::cli_batch2_ext::set_runtime_hooks(None);
    }
}

fn cli6_hook_wait_named_pipe(pipe_name: &str) -> bool {
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    let key = canonicalize_pipe_name(pipe_name)
        .unwrap_or_else(|| pipe_name.replace('/', "\\").to_ascii_lowercase());
    let found = env
        .named_pipe_names
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&key);
    found
}

pub(super) fn cli6_hook_is_named_pipe_handle(handle: u64) -> bool {
    if matches!(
        handle,
        STD_INPUT_SENTINEL | STD_OUTPUT_SENTINEL | STD_ERROR_SENTINEL
    ) {
        return true;
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return false;
    };
    let found = env
        .named_pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&handle);
    found
}

fn cli6_hook_map_view_of_file_ex(
    mapping: *mut c_void,
    desired_access: u32,
    offset_high: u32,
    offset_low: u32,
    bytes_to_map: usize,
    base_addr: *mut c_void,
) -> *mut c_void {
    let offset = (u64::from(offset_high) << 32) | u64::from(offset_low);
    let prot = if (desired_access & 0x0002) != 0 {
        PAGE_READWRITE
    } else if (desired_access & 0x0020) != 0 {
        0x20
    } else {
        0x02
    };
    unsafe {
        hle_map_view_of_file3(
            mapping,
            INVALID_HANDLE_VAL,
            base_addr,
            offset,
            bytes_to_map,
            0,
            prot,
            ptr::null_mut(),
            0,
        )
    }
}

fn cli6_hook_lookup_function_table_entry(addr_base: u64) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let mem = LinuxExecMem::new();
    let mut image_base = 0u64;
    env.seh_dispatch
        .rtl_lookup_function_entry(&mem, addr_base, (&raw mut image_base) as u64)
        .cast_mut()
        .cast::<c_void>()
}

fn cli6_hook_get_module_base_name(module_handle: u64) -> Option<String> {
    let env = LinuxExecEnv::get_env()?;
    let full = module_file_name_str(&env, module_handle as usize as *mut c_void)?;
    let base = full.rsplit(['\\', '/']).next().unwrap_or(&full);
    Some(base.to_owned())
}

pub(super) static LINUX_CLI_BATCH6_HOOKS:
    al_hle::win64_os_ext::cli_batch6_ext::CliBatch6RuntimeHooks =
    al_hle::win64_os_ext::cli_batch6_ext::CliBatch6RuntimeHooks {
        wait_named_pipe: cli6_hook_wait_named_pipe,
        is_named_pipe_handle: cli6_hook_is_named_pipe_handle,
        map_view_of_file_ex: cli6_hook_map_view_of_file_ex,
        lookup_function_table_entry: cli6_hook_lookup_function_table_entry,
        get_module_base_name: cli6_hook_get_module_base_name,
    };

pub(super) struct LinuxCliBatch6HooksGuard;
impl Drop for LinuxCliBatch6HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::cli_batch6_ext::set_runtime_hooks(None);
    }
}

fn cli7_hook_virtual_alloc(
    addr: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    unsafe { hle_virtual_alloc(addr, size, alloc_type, protect) }
}

fn cli7_hook_virtual_free(addr: *mut c_void, size: usize, free_type: u32) -> i32 {
    unsafe { hle_virtual_free(addr, size, free_type) }
}

fn cli7_hook_create_file_mapping_w(
    file: *mut c_void,
    sec_attrs: *mut c_void,
    protect: u32,
    max_high: u32,
    max_low: u32,
    name: *const u16,
) -> *mut c_void {
    unsafe { hle_create_file_mapping_w(file, sec_attrs, protect, max_high, max_low, name) }
}

fn cli7_hook_open_file_mapping_w(
    _desired_access: u32,
    _inherit_handle: i32,
    name: *const u16,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    let Some(target) = (unsafe { read_wstr(name) }).filter(|s| !s.is_empty()) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let found = {
        let map = env
            .file_mappings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.values()
            .find(|m| {
                m.name
                    .as_deref()
                    .is_some_and(|n| n.eq_ignore_ascii_case(&target))
            })
            .map(|m| LinuxFileMapping {
                max_size: m.max_size,
                protect: m.protect,
                backing_file: m.backing_file.clone(),
                shared_anon_file: m.shared_anon_file.clone(),
                name: m.name.clone(),
            })
    };
    let Some(cloned) = found else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return ptr::null_mut();
    };
    let h = env.next_handle.fetch_add(1, Ordering::Relaxed);
    env.file_mappings
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, cloned);
    set_last_error(0);
    h as usize as *mut c_void
}

fn cli7_hook_unmap_view_of_file(base_addr: *const c_void) -> i32 {
    unsafe { hle_unmap_view_of_file(base_addr) }
}

fn cli7_hook_close_handle(handle: *mut c_void) -> i32 {
    unsafe { hle_close_handle(handle) }
}

fn cli7_hook_sleep_ms(ms: u32) {
    unsafe { hle_sleep(ms) };
}

fn cli7_hook_wait_for_single_object(handle: *mut c_void, timeout_ms: u32) -> u32 {
    unsafe { hle_wait_for_single_object(handle, timeout_ms) }
}

fn cli7_hook_load_library_w(name: *const u16) -> *mut c_void {
    unsafe { hle_load_library_w(name) }
}

fn cli7_hook_free_library(h_module: *mut c_void) -> i32 {
    unsafe { hle_free_library(h_module) }
}

fn cli7_hook_get_proc_address(h_module: *mut c_void, proc_name: *const u8) -> *const c_void {
    unsafe { hle_get_proc_address(h_module, proc_name) }
}

fn cli7_hook_create_thread(
    attrs: *mut c_void,
    stack_size: usize,
    start_addr: *const c_void,
    param: *mut c_void,
    creation_flags: u32,
    out_tid: *mut u32,
) -> *mut c_void {
    unsafe {
        hle_create_thread(
            attrs,
            stack_size,
            start_addr,
            param,
            creation_flags,
            out_tid,
        )
    }
}

fn cli7_hook_resume_thread(h_thread: *mut c_void) -> u32 {
    unsafe { hle_resume_thread(h_thread) }
}

fn cli7_hook_terminate_process(h_process: *mut c_void, exit_code: u32) -> i32 {
    unsafe { hle_terminate_process(h_process, exit_code) }
}

fn cli7_hook_exit_process(exit_code: u32) -> ! {
    unsafe { hle_exit_process(exit_code) }
}

fn cli7_hook_query_performance_counter(out: *mut i64) -> i32 {
    unsafe { hle_query_performance_counter(out) }
}

fn cli7_hook_query_performance_frequency(out: *mut i64) -> i32 {
    unsafe { hle_query_performance_frequency(out) }
}

fn cli7_hook_get_current_directory_w(len: u32, buf: *mut u16) -> u32 {
    unsafe { hle_get_current_directory_w(len, buf) }
}

fn cli7_hook_set_current_directory_w(path: *const u16) -> i32 {
    unsafe { hle_set_current_directory_w(path) }
}

fn cli7_hook_get_full_path_name_w(
    file_name: *const u16,
    buf_len: u32,
    buf: *mut u16,
    file_part: *mut *mut u16,
) -> u32 {
    unsafe { hle_get_full_path_name_w(file_name, buf_len, buf, file_part) }
}

fn cli7_hook_flush_file_buffers(h_file: *mut c_void) -> i32 {
    unsafe { hle_flush_file_buffers(h_file) }
}

fn cli7_hook_get_file_attributes_ex_w(name: *const u16, info_level: u32, info: *mut u8) -> i32 {
    unsafe { hle_get_file_attributes_ex_w(name, info_level, info) }
}

#[allow(clippy::too_many_arguments)]
fn cli7_hook_nt_query_directory_file(
    h_file: *mut c_void,
    event: *mut c_void,
    apc_routine: *mut c_void,
    apc_context: *mut c_void,
    io_status_block: *mut [u64; 2],
    file_information: *mut u8,
    length: u32,
    file_info_class: u32,
    return_single_entry: u8,
    file_name: *const u8,
    restart_scan: u8,
) -> i32 {
    unsafe {
        hle_nt_query_directory_file(
            h_file,
            event,
            apc_routine,
            apc_context,
            io_status_block,
            file_information,
            length,
            file_info_class,
            return_single_entry,
            file_name,
            restart_scan,
        )
    }
}

fn cli7_hook_expand_environment_strings_w(src: *const u16, dst: *mut u16, size: u32) -> u32 {
    unsafe { hle_expand_environment_strings_w(src, dst, size) }
}

fn cli7_hook_create_empty_temp_file_w(path: *const u16) -> bool {
    let h = unsafe {
        hle_create_file_w(
            path,
            0x4000_0000, // GENERIC_WRITE
            0,
            ptr::null_mut(),
            4, // OPEN_ALWAYS
            0x80,
            ptr::null_mut(),
        )
    };
    if h == INVALID_HANDLE_VAL || h.is_null() {
        return false;
    }
    let _ = unsafe { hle_close_handle(h) };
    true
}

fn cli7_hook_current_pid() -> u32 {
    unsafe { hle_get_current_process_id() }
}

fn cli7_hook_current_tid() -> u32 {
    GuestTeb::current_thread_id()
}

pub(super) static LINUX_CLI_BATCH7_HOOKS:
    al_hle::win64_os_ext::cli_batch7_ext::CliBatch7RuntimeHooks =
    al_hle::win64_os_ext::cli_batch7_ext::CliBatch7RuntimeHooks {
        virtual_alloc: cli7_hook_virtual_alloc,
        virtual_free: cli7_hook_virtual_free,
        create_file_mapping_w: cli7_hook_create_file_mapping_w,
        open_file_mapping_w: cli7_hook_open_file_mapping_w,
        map_view_of_file_ex: cli6_hook_map_view_of_file_ex,
        unmap_view_of_file: cli7_hook_unmap_view_of_file,
        close_handle: cli7_hook_close_handle,
        sleep_ms: cli7_hook_sleep_ms,
        wait_for_single_object: cli7_hook_wait_for_single_object,
        load_library_w: cli7_hook_load_library_w,
        free_library: cli7_hook_free_library,
        get_proc_address: cli7_hook_get_proc_address,
        create_thread: cli7_hook_create_thread,
        resume_thread: cli7_hook_resume_thread,
        terminate_process: cli7_hook_terminate_process,
        exit_process: cli7_hook_exit_process,
        query_performance_counter: cli7_hook_query_performance_counter,
        query_performance_frequency: cli7_hook_query_performance_frequency,
        get_current_directory_w: cli7_hook_get_current_directory_w,
        set_current_directory_w: cli7_hook_set_current_directory_w,
        get_full_path_name_w: cli7_hook_get_full_path_name_w,
        flush_file_buffers: cli7_hook_flush_file_buffers,
        get_file_attributes_ex_w: cli7_hook_get_file_attributes_ex_w,
        nt_query_directory_file: cli7_hook_nt_query_directory_file,
        expand_environment_strings_w: cli7_hook_expand_environment_strings_w,
        create_empty_temp_file_w: cli7_hook_create_empty_temp_file_w,
        current_pid: cli7_hook_current_pid,
        current_tid: cli7_hook_current_tid,
    };

pub(super) struct LinuxCliBatch7HooksGuard;
impl Drop for LinuxCliBatch7HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::cli_batch7_ext::set_runtime_hooks(None);
    }
}

pub(super) fn cli8_hook_current_thread_stack_limits() -> (usize, usize) {
    if let Some(teb) = unsafe { active_guest_teb_words() } {
        // SAFETY: `teb` points to the current thread's `GuestTeb` NT_TIB words.
        let high = unsafe { *teb.add(1) } as usize;
        let low = unsafe { *teb.add(2) } as usize;
        if high > low {
            return (low, high);
        }
    }
    let anchor = 0usize;
    let sp = (&raw const anchor as usize) & !0xFFF;
    (sp.saturating_sub(1024 * 1024), sp.saturating_add(64 * 1024))
}

fn cli8_hook_open_event_w(_access: u32, _inherit: i32, name: &str) -> Option<*mut c_void> {
    let env = LinuxExecEnv::get_env()?;
    let res = env
        .named_events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(name)
        .copied()
        .map(|h| h as usize as *mut c_void);
    res
}

pub(super) fn cli8_hook_is_named_pipe_handle(handle: usize) -> bool {
    cli6_hook_is_named_pipe_handle(handle as u64)
}

fn cli8_hook_create_directory_w(dir: &str) -> Result<(), u32> {
    let env = LinuxExecEnv::get_env().ok_or(ERROR_ACCESS_DENIED)?;
    let host = resolve_linux_path(&env, dir);
    fs::create_dir(&host).map_err(|_| ERROR_ACCESS_DENIED)
}

fn cli8_hook_wait_on_address(
    addr: *const c_void,
    cmp_addr: *const c_void,
    size: usize,
    timeout_ms: u32,
) -> bool {
    unsafe { hle_wait_on_address(addr, cmp_addr, size, timeout_ms) != 0 }
}

fn cli8_hook_wake_address_single(addr: *const c_void) {
    unsafe { hle_wake_by_address_single(addr) }
}

fn cli8_hook_wake_address_all(addr: *const c_void) {
    unsafe { hle_wake_by_address_all(addr) }
}

pub(super) fn cli8_hook_local_alloc(flags: u32, bytes: usize) -> *mut c_void {
    unsafe { hle_local_alloc(flags, bytes) }
}

pub(super) fn cli8_hook_local_free(ptr_val: *mut c_void) -> *mut c_void {
    unsafe { hle_local_free(ptr_val) }
}

pub(super) fn cli8_hook_global_lock(ptr_val: *mut c_void) -> *mut c_void {
    unsafe { hle_global_lock(ptr_val) }
}

pub(super) fn cli8_hook_global_size(ptr_val: *mut c_void) -> usize {
    let sz = unsafe { hle_heap_size(ptr::null_mut(), 0, ptr_val) };
    if sz == usize::MAX {
        0
    } else {
        sz
    }
}

fn cli8_hook_crt_open_wide(raw_path: &str, oflag: i32, _pmode: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let acc = oflag & 0x0003;
    let create = (oflag & 0x0100) != 0;
    let trunc = (oflag & 0x0200) != 0;
    let append = (oflag & 0x0008) != 0;
    let excl = (oflag & 0x0400) != 0;
    let mode = match (acc, create, trunc, append, excl) {
        (0, false, false, false, _) => "r",
        (2, false, false, false, _) => "r+",
        (_, _, true, false, true) => "wx+",
        (_, _, true, false, false) => "w+",
        (_, _, _, true, true) => "ax+",
        (_, _, _, true, false) => "a+",
        (1, true, false, false, true) => "wx",
        (1, true, false, false, false) => "w",
        (2, true, false, false, true) => "wx+",
        (2, true, false, false, false) => "w+",
        _ => "r",
    };
    match open_crt_fd_by_path(&env, raw_path, mode) {
        Ok(fd) => {
            set_crt_errno(&env, 0);
            fd
        }
        Err(err) => {
            set_crt_errno(&env, err);
            -1
        }
    }
}

fn cli8_hook_crt_lseek(fd: i32, offset: i32, origin: i32) -> i32 {
    unsafe { hle_crt_lseeki64(fd, i64::from(offset), origin) as i32 }
}

fn cli8_hook_crt_commit(fd: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if matches!(fd, 0..=2) {
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        return 0;
    }
    let file_opt = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| Arc::clone(&e.file));
    let Some(file_arc) = file_opt else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let mut g = file_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = g.file.flush();
    0
}

fn cli8_hook_crt_dup(fd: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    let entry_opt = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd)
        .map(|e| (Arc::clone(&e.file), e.win_handle));
    let Some((file_arc, win_handle)) = entry_opt else {
        set_crt_errno(&env, 9);
        return -1;
    };
    let new_fd = env.next_crt_fd.fetch_add(1, Ordering::Relaxed);
    env.crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            new_fd,
            CrtFdEntry {
                file: file_arc,
                win_handle,
            },
        );
    new_fd
}

fn cli8_hook_crt_dup2(fd1: i32, fd2: i32) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    if fd2 < 0 {
        set_crt_errno(&env, 9);
        return -1;
    }
    let entry_opt = env
        .crt_fds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&fd1)
        .map(|e| (Arc::clone(&e.file), e.win_handle));
    let Some((file_arc, win_handle)) = entry_opt else {
        set_crt_errno(&env, 9);
        return -1;
    };
    if fd1 != fd2 {
        env.crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                fd2,
                CrtFdEntry {
                    file: file_arc,
                    win_handle,
                },
            );
    }
    0
}

fn cli8_hook_crt_fd_exists(fd: i32) -> bool {
    LinuxExecEnv::get_env().is_some_and(|env| {
        env.crt_fds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&fd)
    })
}

pub(super) fn cli8_hook_crt_wgetenv(name: &str) -> Option<*const u16> {
    let env = LinuxExecEnv::get_env()?;
    let val = resolve_guest_env_var(&env, name, true)?;
    let mut cache = env
        .wgetenv_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = cache.entry(name.to_ascii_uppercase()).or_insert_with(|| {
        let mut units: Vec<u16> = val.encode_utf16().collect();
        units.push(0);
        Pin::new(units.into_boxed_slice())
    });
    Some(entry.as_ptr())
}

pub(super) fn cli8_hook_crt_wputenv(name: &str, value: Option<&str>) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    env.sys_services
        .set_sandbox_env_var(name, value.unwrap_or_default().to_owned());
    env.getenv_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(name);
    env.wgetenv_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&name.to_ascii_uppercase());
    0
}

fn cli8_hook_crt_set_errno(err: i32) {
    if let Some(env) = LinuxExecEnv::get_env() {
        set_crt_errno(&env, err);
    }
}

pub(super) static LINUX_CLI_BATCH8_HOOKS:
    al_hle::win64_os_ext::cli_batch8_ext::CliBatch8RuntimeHooks =
    al_hle::win64_os_ext::cli_batch8_ext::CliBatch8RuntimeHooks {
        current_thread_stack_limits: cli8_hook_current_thread_stack_limits,
        open_event_w: cli8_hook_open_event_w,
        create_directory_w: cli8_hook_create_directory_w,
        is_named_pipe_handle: cli8_hook_is_named_pipe_handle,
        wait_on_address: cli8_hook_wait_on_address,
        wake_address_single: cli8_hook_wake_address_single,
        wake_address_all: cli8_hook_wake_address_all,
        local_alloc: cli8_hook_local_alloc,
        local_free: cli8_hook_local_free,
        global_lock: cli8_hook_global_lock,
        global_size: cli8_hook_global_size,
        crt_open_wide: cli8_hook_crt_open_wide,
        crt_lseek: cli8_hook_crt_lseek,
        crt_commit: cli8_hook_crt_commit,
        crt_dup: cli8_hook_crt_dup,
        crt_dup2: cli8_hook_crt_dup2,
        crt_fd_exists: cli8_hook_crt_fd_exists,
        crt_wgetenv: cli8_hook_crt_wgetenv,
        crt_wputenv: cli8_hook_crt_wputenv,
        crt_set_errno: cli8_hook_crt_set_errno,
    };

pub(super) struct LinuxCliBatch8HooksGuard;
impl Drop for LinuxCliBatch8HooksGuard {
    fn drop(&mut self) {
        al_hle::win64_os_ext::cli_batch8_ext::set_runtime_hooks(None);
    }
}
