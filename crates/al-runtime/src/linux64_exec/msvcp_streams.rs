//! MSVCP140 `basic_istream` / `basic_streambuf` live stream bridges and MSVC x64 RTTI cast.
//!
//! Extracted from `linux64_exec.rs` to keep the main runtime engine well below the
//! repository `max-blob-size` limit on both LF and CRLF checkouts.

use super::*;

/// Maps an MSVC `std::ios_base::openmode` bitmask to a C `fopen` mode string
/// following MSVC `<fstream>` `_Fiopen` semantics.
pub(super) fn msvc_openmode_to_fopen_mode(mode: i32) -> Option<&'static str> {
    const IOS_IN: i32 = 0x01;
    const IOS_OUT: i32 = 0x02;
    const IOS_ATE: i32 = 0x04;
    const IOS_APP: i32 = 0x08;
    const IOS_TRUNC: i32 = 0x10;
    const IOS_BINARY: i32 = 0x20;
    const IOS_NOCREATE: i32 = 0x40;
    const IOS_NOREPLACE: i32 = 0x80;

    let binary = (mode & IOS_BINARY) != 0;
    let noreplace = (mode & IOS_NOREPLACE) != 0;
    // `IOS_ATE` is handled by the caller seeking after open; `_Nocreate` uses existing file checks.
    let base = mode & !(IOS_ATE | IOS_BINARY | IOS_NOCREATE | IOS_NOREPLACE);
    let m = match base {
        x if x == IOS_IN => {
            if binary {
                "rb"
            } else {
                "r"
            }
        }
        x if x == IOS_OUT || x == (IOS_OUT | IOS_TRUNC) => match (binary, noreplace) {
            (true, true) => "wbx",
            (true, false) => "wb",
            (false, true) => "wx",
            (false, false) => "w",
        },
        x if x == IOS_APP || x == (IOS_OUT | IOS_APP) => {
            if binary {
                "ab"
            } else {
                "a"
            }
        }
        x if x == (IOS_IN | IOS_OUT) => {
            if binary {
                "r+b"
            } else {
                "r+"
            }
        }
        x if x == (IOS_IN | IOS_OUT | IOS_TRUNC) => match (binary, noreplace) {
            (true, true) => "w+bx",
            (true, false) => "w+b",
            (false, true) => "w+x",
            (false, false) => "w+",
        },
        x if x == (IOS_IN | IOS_APP) || x == (IOS_IN | IOS_OUT | IOS_APP) => {
            if binary {
                "a+b"
            } else {
                "a+"
            }
        }
        _ => return None,
    };
    Some(m)
}

pub(super) unsafe extern "win64" fn hle_std_fiopen_a(
    filename: *const u8,
    mode: i32,
    _prot: i32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z",
        HleCallDisposition::Handled,
    );
    let (Some(path), Some(mode_s)) = (read_cstr(filename), msvc_openmode_to_fopen_mode(mode))
    else {
        set_crt_errno(&env, 22);
        return ptr::null_mut();
    };
    match open_crt_fd_by_path(&env, &path, mode_s) {
        Ok(fd) => {
            set_crt_errno(&env, 0);
            alloc_crt_stream_for_fd(&env, fd)
        }
        Err(e) => {
            set_crt_errno(&env, e);
            ptr::null_mut()
        }
    }
}

pub(super) unsafe extern "win64" fn hle_std_fiopen_w(
    filename: *const u16,
    mode: i32,
    _prot: i32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z",
        HleCallDisposition::Handled,
    );
    let (Some(path), Some(mode_s)) = (read_wstr(filename), msvc_openmode_to_fopen_mode(mode))
    else {
        set_crt_errno(&env, 22);
        return ptr::null_mut();
    };
    match open_crt_fd_by_path(&env, &path, mode_s) {
        Ok(fd) => {
            set_crt_errno(&env, 0);
            alloc_crt_stream_for_fd(&env, fd)
        }
        Err(e) => {
            set_crt_errno(&env, e);
            ptr::null_mut()
        }
    }
}

unsafe fn istream_ios_and_file(
    env: &LinuxExecEnv,
    this: *mut u8,
) -> Option<(*mut u8, *mut u8, Option<*mut c_void>)> {
    if this.is_null() || (this as usize as u64) < MIN_VALID_GUEST_ADDR {
        return None;
    }
    let vbtable = ptr::read_unaligned(this.cast::<*const i32>());
    if vbtable.is_null() || (vbtable as usize as u64) < MIN_VALID_GUEST_ADDR {
        return None;
    }
    let ios_off = ptr::read_unaligned(vbtable.add(1));
    if !(0..=0x400).contains(&ios_off) {
        return None;
    }
    let ios = this.add(ios_off as usize);
    let sb = ptr::read_unaligned(ios.add(0x48).cast::<*mut u8>());
    if sb.is_null() || (sb as usize as u64) < MIN_VALID_GUEST_ADDR {
        return None;
    }
    let file_ptr = ptr::read_unaligned(sb.add(0x80).cast::<*mut c_void>());
    let live_file = if !file_ptr.is_null() {
        let is_live = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&(file_ptr as usize));
        is_live.then_some(file_ptr)
    } else {
        None
    };
    Some((ios, sb, live_file))
}

unsafe fn read_from_streambuf_get_area(sb: *mut u8, dst: &mut [u8]) -> usize {
    let ig_next = ptr::read_unaligned(sb.add(0x38).cast::<*mut *mut u8>());
    let ig_count = ptr::read_unaligned(sb.add(0x50).cast::<*mut i32>());
    if ig_next.is_null() || ig_count.is_null() {
        return 0;
    }
    let avail = ptr::read_unaligned(ig_count);
    let src = ptr::read_unaligned(ig_next);
    if avail <= 0 || src.is_null() || (src as usize as u64) < MIN_VALID_GUEST_ADDR {
        return 0;
    }
    let take = (avail as usize).min(dst.len());
    ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), take);
    ptr::write_unaligned(ig_next, src.add(take));
    ptr::write_unaligned(ig_count, avail - take as i32);
    take
}

pub(super) unsafe extern "win64" fn hle_msvcp_istream_read(
    this: *mut c_void,
    buf: *mut u8,
    count: i64,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return this;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z",
        HleCallDisposition::Handled,
    );
    if this.is_null() || buf.is_null() || count <= 0 {
        return this;
    }
    let this_u8 = this.cast::<u8>();
    let Some((ios, sb, live_file)) = istream_ios_and_file(&env, this_u8) else {
        return this;
    };
    let dst = std::slice::from_raw_parts_mut(buf, count as usize);
    let mut got = read_from_streambuf_get_area(sb, dst);
    if got < dst.len() {
        if let Some(file_ptr) = live_file {
            got += read_crt_stream(&env, file_ptr, &mut dst[got..]);
        }
    }
    // MSVC x64 `basic_istream::_Chcount` sits at offset +0x08.
    ptr::write_unaligned(this_u8.add(0x08).cast::<i64>(), got as i64);
    if got < dst.len() {
        // Set `eofbit | failbit` (0x01 | 0x02) on `ios_base::_Mystate` (+0x10).
        let state_ptr = ios.add(0x10).cast::<i32>();
        let cur_state = ptr::read_unaligned(state_ptr);
        ptr::write_unaligned(state_ptr, cur_state | 0x03);
    }
    this
}

pub(super) unsafe extern "win64" fn hle_msvcp_streambuf_xsgetn(
    this: *mut c_void,
    buf: *mut u8,
    count: i64,
) -> i64 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z",
        HleCallDisposition::Handled,
    );
    if this.is_null() || buf.is_null() || count <= 0 {
        return 0;
    }
    let sb = this.cast::<u8>();
    let dst = std::slice::from_raw_parts_mut(buf, count as usize);
    let mut got = read_from_streambuf_get_area(sb, dst);
    if got < dst.len() {
        let file_ptr = ptr::read_unaligned(sb.add(0x80).cast::<*mut c_void>());
        if !file_ptr.is_null() {
            let is_live = env
                .crt_streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&(file_ptr as usize));
            if is_live {
                got += read_crt_stream(&env, file_ptr, &mut dst[got..]);
            }
        }
    }
    got as i64
}

pub(super) unsafe extern "win64" fn hle_msvcp_istream_tellg(
    this: *mut c_void,
    ret_fpos: *mut [i64; 3],
) -> *mut [i64; 3] {
    if ret_fpos.is_null() {
        return ret_fpos;
    }
    *ret_fpos = [0, -1, 0];
    let Some(env) = LinuxExecEnv::get_env() else {
        return ret_fpos;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
        HleCallDisposition::Handled,
    );
    if let Some((_ios, sb, Some(file_ptr))) = istream_ios_and_file(&env, this.cast::<u8>()) {
        let mut pos = 0i64;
        if hle_crt_fgetpos(file_ptr, &mut pos) == 0 {
            let ig_count = ptr::read_unaligned(sb.add(0x50).cast::<*const i32>());
            let buffered = if !ig_count.is_null() {
                i64::from(ptr::read_unaligned(ig_count).max(0))
            } else {
                0
            };
            *ret_fpos = [pos.saturating_sub(buffered).max(0), 0, 0];
        }
    }
    ret_fpos
}

pub(super) unsafe extern "win64" fn hle_msvcp_istream_seekg_off(
    this: *mut c_void,
    off: i64,
    way: i32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return this;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
        HleCallDisposition::Handled,
    );
    if let Some((ios, sb, Some(file_ptr))) = istream_ios_and_file(&env, this.cast::<u8>()) {
        let fd = {
            let mut streams = env
                .crt_streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            streams.get_mut(&(file_ptr as usize)).map(|st| {
                st.unget_buf.clear();
                st.eof = false;
                st.fd
            })
        };
        if let Some(fd) = fd {
            let file_arc = env
                .crt_fds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&fd)
                .map(|e| Arc::clone(&e.file));
            if let Some(file_arc) = file_arc {
                let mut g = file_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let seek_from = match way {
                    0 => SeekFrom::Start(off.max(0) as u64),
                    1 => SeekFrom::Current(off),
                    2 => SeekFrom::End(off),
                    _ => SeekFrom::Current(0),
                };
                if let Ok(new_pos) = g.file.seek(seek_from) {
                    g.cursor = new_pos;
                    let ig_count = ptr::read_unaligned(sb.add(0x50).cast::<*mut i32>());
                    if !ig_count.is_null() {
                        ptr::write_unaligned(ig_count, 0);
                    }
                    // Clear eofbit on successful seek.
                    let state_ptr = ios.add(0x10).cast::<i32>();
                    ptr::write_unaligned(state_ptr, ptr::read_unaligned(state_ptr) & !1);
                } else {
                    let state_ptr = ios.add(0x10).cast::<i32>();
                    ptr::write_unaligned(state_ptr, ptr::read_unaligned(state_ptr) | 2);
                }
            }
        }
    }
    this
}

pub(super) unsafe extern "win64" fn hle_msvcp_istream_seekg_fpos(
    this: *mut c_void,
    pos: *const [i64; 3],
) -> *mut c_void {
    if pos.is_null() {
        return this;
    }
    let fpos = ptr::read_unaligned(pos);
    let abs_off = fpos[0].saturating_add(fpos[1]).max(0);
    hle_msvcp_istream_seekg_off(this, abs_off, 0)
}

unsafe fn streambuf_live_file(env: &LinuxExecEnv, sb: *mut u8) -> Option<*mut c_void> {
    if sb.is_null() || (sb as usize as u64) < MIN_VALID_GUEST_ADDR {
        return None;
    }
    let file_ptr = ptr::read_unaligned(sb.add(0x80).cast::<*mut c_void>());
    if file_ptr.is_null() {
        return None;
    }
    let is_live = env
        .crt_streams
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&(file_ptr as usize));
    is_live.then_some(file_ptr)
}

unsafe fn streambuf_peek_byte(env: &LinuxExecEnv, sb: *mut u8) -> i32 {
    if sb.is_null() || (sb as usize as u64) < MIN_VALID_GUEST_ADDR {
        return -1;
    }
    let ig_next = ptr::read_unaligned(sb.add(0x38).cast::<*mut *mut u8>());
    let ig_count = ptr::read_unaligned(sb.add(0x50).cast::<*mut i32>());
    if !ig_next.is_null() && !ig_count.is_null() {
        let avail = ptr::read_unaligned(ig_count);
        let src = ptr::read_unaligned(ig_next);
        if avail > 0 && !src.is_null() && (src as usize as u64) >= MIN_VALID_GUEST_ADDR {
            return i32::from(ptr::read_unaligned(src));
        }
    }
    let Some(file_ptr) = streambuf_live_file(env, sb) else {
        return -1;
    };
    let mut b = [0u8; 1];
    if read_crt_stream(env, file_ptr, &mut b) == 1 {
        let mut streams = env
            .crt_streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(st) = streams.get_mut(&(file_ptr as usize)) {
            st.unget_buf.push(b[0]);
            st.eof = false;
        }
        i32::from(b[0])
    } else {
        -1
    }
}

unsafe fn streambuf_bump_byte(env: &LinuxExecEnv, sb: *mut u8) -> i32 {
    if sb.is_null() || (sb as usize as u64) < MIN_VALID_GUEST_ADDR {
        return -1;
    }
    let mut b = [0u8; 1];
    if read_from_streambuf_get_area(sb, &mut b) == 1 {
        return i32::from(b[0]);
    }
    let Some(file_ptr) = streambuf_live_file(env, sb) else {
        return -1;
    };
    if read_crt_stream(env, file_ptr, &mut b) == 1 {
        i32::from(b[0])
    } else {
        -1
    }
}

pub(super) unsafe extern "win64" fn hle_msvcp_streambuf_sgetc(this: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?sgetc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        HleCallDisposition::Handled,
    );
    streambuf_peek_byte(&env, this.cast::<u8>())
}

pub(super) unsafe extern "win64" fn hle_msvcp_streambuf_sbumpc(this: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?sbumpc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        HleCallDisposition::Handled,
    );
    streambuf_bump_byte(&env, this.cast::<u8>())
}

pub(super) unsafe extern "win64" fn hle_msvcp_streambuf_snextc(this: *mut c_void) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?snextc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        HleCallDisposition::Handled,
    );
    let sb = this.cast::<u8>();
    if streambuf_bump_byte(&env, sb) < 0 {
        return -1;
    }
    streambuf_peek_byte(&env, sb)
}

unsafe extern "win64" fn hle_msvcp_istream_peek_inner(
    this: *mut c_void,
    regs: *const CapturedRegisters,
) -> i32 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return -1;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?peek@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAHXZ",
        HleCallDisposition::Handled,
    );
    let this_u8 = this.cast::<u8>();
    let Some((ios, sb, _)) = istream_ios_and_file(&env, this_u8) else {
        return -1;
    };
    ptr::write_unaligned(this_u8.add(0x08).cast::<i64>(), 0);
    let state_ptr = ios.add(0x10).cast::<i32>();
    if ptr::read_unaligned(state_ptr) != 0 {
        return -1;
    }
    let ch = streambuf_peek_byte(&env, sb);
    if ch < 0 {
        let new_state = ptr::read_unaligned(state_ptr) | 0x01;
        ptr::write_unaligned(state_ptr, new_state);
        // MSVC x64 `ios_base::_Except` sits at offset +0x14.
        let except_mask = ptr::read_unaligned(ios.add(0x14).cast::<i32>());
        if (new_state & except_mask) != 0 && !regs.is_null() {
            let meta = cxx_eh::synthetic_ios_failure_metadata();
            *hle_vcrt_current_exception() = meta.exc_object_addr as usize as *mut c_void;
            cxx_eh::TLS_CXX_EH.with(|st| {
                let mut s = st.borrow_mut();
                s.uncaught_exceptions = s.uncaught_exceptions.saturating_add(1);
            });
            let params = [
                u64::from(cxx_eh::EH_MAGIC_NUMBER1),
                meta.exc_object_addr,
                meta.throw_info_addr,
                meta.image_base,
            ];
            let _ = dispatch_win64_exception_with_regs(
                cxx_eh::EH_EXCEPTION_NUMBER,
                crate::seh_unwind_ex::EXCEPTION_NONCONTINUABLE,
                &params,
                regs,
            );
            cxx_eh::TLS_CXX_EH.with(|st| {
                let mut s = st.borrow_mut();
                s.uncaught_exceptions = s.uncaught_exceptions.saturating_sub(1).max(0);
            });
        }
    }
    ch
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
pub(super) unsafe extern "win64" fn hle_msvcp_istream_peek(_this: *mut c_void) -> i32 {
    core::arch::naked_asm!(
        "pushfq",
        "sub rsp, 0x1D0",
        "mov [rsp + 0x20], rax",
        "mov [rsp + 0x28], rcx",
        "mov [rsp + 0x30], rdx",
        "mov [rsp + 0x38], rbx",
        "lea rax, [rsp + 0x1E0]",
        "mov [rsp + 0x40], rax",
        "mov [rsp + 0x48], rbp",
        "mov [rsp + 0x50], rsi",
        "mov [rsp + 0x58], rdi",
        "mov [rsp + 0x60], r8",
        "mov [rsp + 0x68], r9",
        "mov [rsp + 0x70], r10",
        "mov [rsp + 0x78], r11",
        "mov [rsp + 0x80], r12",
        "mov [rsp + 0x88], r13",
        "mov [rsp + 0x90], r14",
        "mov [rsp + 0x98], r15",
        "mov rax, [rsp + 0x1D8]",
        "mov [rsp + 0xA0], rax",
        "mov eax, dword ptr [rsp + 0x1D0]",
        "mov dword ptr [rsp + 0xA8], eax",
        "stmxcsr dword ptr [rsp + 0xAC]",
        "mov eax, cs",
        "mov word ptr [rsp + 0xB0], ax",
        "mov eax, ds",
        "mov word ptr [rsp + 0xB2], ax",
        "mov eax, es",
        "mov word ptr [rsp + 0xB4], ax",
        "mov eax, fs",
        "mov word ptr [rsp + 0xB6], ax",
        "mov eax, gs",
        "mov word ptr [rsp + 0xB8], ax",
        "mov eax, ss",
        "mov word ptr [rsp + 0xBA], ax",
        "mov dword ptr [rsp + 0xBC], 0",
        "movdqu [rsp + 0xC0], xmm0",
        "movdqu [rsp + 0xD0], xmm1",
        "movdqu [rsp + 0xE0], xmm2",
        "movdqu [rsp + 0xF0], xmm3",
        "movdqu [rsp + 0x100], xmm4",
        "movdqu [rsp + 0x110], xmm5",
        "movdqu [rsp + 0x120], xmm6",
        "movdqu [rsp + 0x130], xmm7",
        "movdqu [rsp + 0x140], xmm8",
        "movdqu [rsp + 0x150], xmm9",
        "movdqu [rsp + 0x160], xmm10",
        "movdqu [rsp + 0x170], xmm11",
        "movdqu [rsp + 0x180], xmm12",
        "movdqu [rsp + 0x190], xmm13",
        "movdqu [rsp + 0x1A0], xmm14",
        "movdqu [rsp + 0x1B0], xmm15",
        "lea rdx, [rsp + 0x20]",
        "cld",
        "call {inner}",
        "add rsp, 0x1D0",
        "popfq",
        "ret",
        inner = sym hle_msvcp_istream_peek_inner,
    );
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) unsafe extern "win64" fn hle_msvcp_istream_peek(this: *mut c_void) -> i32 {
    hle_msvcp_istream_peek_inner(this, ptr::null())
}

pub(super) unsafe extern "win64" fn hle_msvcp_istream_ipfx(this: *mut c_void, noskip: u8) -> u8 {
    let Some(env) = LinuxExecEnv::get_env() else {
        return 0;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?_Ipfx@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_N_N@Z",
        HleCallDisposition::Handled,
    );
    let this_u8 = this.cast::<u8>();
    let Some((ios, sb, _)) = istream_ios_and_file(&env, this_u8) else {
        return 0;
    };
    let state_ptr = ios.add(0x10).cast::<i32>();
    let state = ptr::read_unaligned(state_ptr);
    if state != 0 {
        ptr::write_unaligned(state_ptr, state | 0x02);
        return 0;
    }
    if noskip == 0 {
        loop {
            let ch = streambuf_peek_byte(&env, sb);
            if ch < 0 {
                ptr::write_unaligned(state_ptr, ptr::read_unaligned(state_ptr) | 0x03);
                return 0;
            }
            if matches!(ch as u8, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
                let _ = streambuf_bump_byte(&env, sb);
            } else {
                break;
            }
        }
    }
    u8::from(ptr::read_unaligned(state_ptr) == 0)
}

pub(super) unsafe extern "win64" fn hle_msvcp_istream_extract_u32(
    this: *mut c_void,
    out: *mut u32,
) -> *mut c_void {
    let Some(env) = LinuxExecEnv::get_env() else {
        return this;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAI@Z",
        HleCallDisposition::Handled,
    );
    if hle_msvcp_istream_ipfx(this, 0) == 0 {
        return this;
    }
    let this_u8 = this.cast::<u8>();
    let Some((ios, sb, _)) = istream_ios_and_file(&env, this_u8) else {
        return this;
    };
    let state_ptr = ios.add(0x10).cast::<i32>();
    let mut val: u64 = 0;
    let mut any_digit = false;
    let mut overflow = false;
    let first = streambuf_peek_byte(&env, sb);
    if first == i32::from(b'+') {
        let _ = streambuf_bump_byte(&env, sb);
    }
    loop {
        let ch = streambuf_peek_byte(&env, sb);
        if ch < 0 {
            ptr::write_unaligned(state_ptr, ptr::read_unaligned(state_ptr) | 0x01);
            break;
        }
        let b = ch as u8;
        if b.is_ascii_digit() {
            let _ = streambuf_bump_byte(&env, sb);
            any_digit = true;
            val = val.saturating_mul(10).saturating_add(u64::from(b - b'0'));
            if val > u64::from(u32::MAX) {
                overflow = true;
            }
        } else {
            break;
        }
    }
    if !any_digit || overflow {
        ptr::write_unaligned(state_ptr, ptr::read_unaligned(state_ptr) | 0x02);
        if !out.is_null() {
            ptr::write_unaligned(out, if overflow { u32::MAX } else { 0 });
        }
    } else if !out.is_null() {
        ptr::write_unaligned(out, val as u32);
    }
    this
}

pub(super) unsafe extern "win64" fn hle_msvcp_istream_swap(this: *mut c_void, other: *mut c_void) {
    if let Some(env) = LinuxExecEnv::get_env() {
        env.recorder.record_hle_call(
            "msvcp140.dll",
            "?swap@?$basic_istream@DU?$char_traits@D@std@@@std@@IEAAXAEAV12@@Z",
            HleCallDisposition::Handled,
        );
    }
    if this.is_null()
        || other.is_null()
        || this == other
        || (this as usize as u64) < MIN_VALID_GUEST_ADDR
        || (other as usize as u64) < MIN_VALID_GUEST_ADDR
    {
        return;
    }
    let a = this.cast::<u8>();
    let b = other.cast::<u8>();
    // Swap `basic_istream::_Chcount` at offset +0x08.
    let ch_a = ptr::read_unaligned(a.add(0x08).cast::<i64>());
    let ch_b = ptr::read_unaligned(b.add(0x08).cast::<i64>());
    ptr::write_unaligned(a.add(0x08).cast::<i64>(), ch_b);
    ptr::write_unaligned(b.add(0x08).cast::<i64>(), ch_a);

    // Per C++ [basic.ios.members], `basic_ios::swap` swaps `ios_base` state/flags/locale
    // (`0x10..0x48`), `tie` (`0x50..0x58`), and `fill` (`0x58`), while explicitly preserving
    // each stream's own `rdbuf()` pointer (`_Mystrbuf` at `0x48..0x50`).
    let vt_a = ptr::read_unaligned(a.cast::<*const i32>());
    let vt_b = ptr::read_unaligned(b.cast::<*const i32>());
    if !vt_a.is_null()
        && !vt_b.is_null()
        && (vt_a as usize as u64) >= MIN_VALID_GUEST_ADDR
        && (vt_b as usize as u64) >= MIN_VALID_GUEST_ADDR
    {
        let off_a = ptr::read_unaligned(vt_a.add(1));
        let off_b = ptr::read_unaligned(vt_b.add(1));
        if (0..=4096).contains(&off_a) && (0..=4096).contains(&off_b) {
            let ios_a = a.add(off_a as usize);
            let ios_b = b.add(off_b as usize);
            for off in (0x10..0x48usize).chain(0x50..0x59usize) {
                let va = ptr::read_unaligned(ios_a.add(off));
                let vb = ptr::read_unaligned(ios_b.add(off));
                ptr::write_unaligned(ios_a.add(off), vb);
                ptr::write_unaligned(ios_b.add(off), va);
            }
        }
    }
}

pub(super) unsafe extern "win64" fn hle_msvcp_streambuf_pubseekoff(
    this: *mut c_void,
    ret_fpos: *mut [i64; 3],
    off: i64,
    way: i32,
    _mode: i32,
) -> *mut [i64; 3] {
    if ret_fpos.is_null() {
        return ret_fpos;
    }
    *ret_fpos = [0, -1, 0];
    let Some(env) = LinuxExecEnv::get_env() else {
        return ret_fpos;
    };
    env.recorder.record_hle_call(
        "msvcp140.dll",
        "?pubseekoff@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@_JHH@Z",
        HleCallDisposition::Handled,
    );
    let sb = this.cast::<u8>();
    if let Some(file_ptr) = streambuf_live_file(&env, sb) {
        let fd = {
            let mut streams = env
                .crt_streams
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            streams.get_mut(&(file_ptr as usize)).map(|st| {
                st.unget_buf.clear();
                st.eof = false;
                st.fd
            })
        };
        if let Some(fd) = fd {
            let file_arc = env
                .crt_fds
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&fd)
                .map(|e| Arc::clone(&e.file));
            if let Some(file_arc) = file_arc {
                let mut g = file_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let seek_from = match way {
                    0 => SeekFrom::Start(off.max(0) as u64),
                    1 => SeekFrom::Current(off),
                    2 => SeekFrom::End(off),
                    _ => SeekFrom::Current(0),
                };
                if let Ok(new_pos) = g.file.seek(seek_from) {
                    g.cursor = new_pos;
                    let ig_count = ptr::read_unaligned(sb.add(0x50).cast::<*mut i32>());
                    if !ig_count.is_null() {
                        ptr::write_unaligned(ig_count, 0);
                    }
                    *ret_fpos = [new_pos as i64, 0, 0];
                }
            }
        }
    }
    ret_fpos
}

fn is_range_in_guest_ranges(ranges: &[(u64, u64)], addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    ranges.iter().any(|&(base, size)| {
        base.checked_add(size)
            .is_some_and(|mod_end| addr >= base && end <= mod_end)
    })
}

fn read_type_descriptor_name(ranges: &[(u64, u64)], td_addr: u64) -> Option<Vec<u8>> {
    // MSVC x64 TypeDescriptor layout: pVFTable (0x00), spare (0x08), name[] (0x10).
    let name_addr = td_addr.checked_add(0x10)?;
    if !is_range_in_guest_ranges(ranges, name_addr, 1) {
        return None;
    }
    let mut out = Vec::with_capacity(64);
    for i in 0..512u64 {
        let p = name_addr.checked_add(i)?;
        if !is_range_in_guest_ranges(ranges, p, 1) {
            return None;
        }
        // SAFETY: Verified `p` falls inside a mapped guest PE64 image range.
        let b = unsafe { ptr::read_unaligned(p as usize as *const u8) };
        if b == 0 {
            return Some(out);
        }
        out.push(b);
    }
    None
}

/// Performs an MSVC x64 RTTI `__RTDynamicCast` lookup using `CompleteObjectLocator`
/// (revision 1, RVA-based), `ClassHierarchyDescriptor`, and `BaseClassArray`.
///
/// Validates all RTTI metadata pointers against `image_ranges` before dereferencing.
pub(super) unsafe fn msvc_rtti_dynamic_cast_addr(
    inptr: u64,
    _vfdelta: i32,
    _src_type: u64,
    target_type: u64,
    image_ranges: &[(u64, u64)],
) -> u64 {
    if inptr < MIN_VALID_GUEST_ADDR || target_type < MIN_VALID_GUEST_ADDR {
        return 0;
    }
    let target_name = read_type_descriptor_name(image_ranges, target_type);
    // Read vtable pointer from object start, then CompleteObjectLocator pointer at vtable[-1].
    let vtable = ptr::read_unaligned(inptr as usize as *const u64);
    let Some(col_slot) = vtable.checked_sub(8) else {
        return 0;
    };
    if !is_range_in_guest_ranges(image_ranges, col_slot, 8) {
        return 0;
    }
    let col_addr = ptr::read_unaligned(col_slot as usize as *const u64);
    if !is_range_in_guest_ranges(image_ranges, col_addr, 24) {
        return 0;
    }
    let sig = ptr::read_unaligned(col_addr as usize as *const u32);
    if sig != 1 {
        return 0;
    }
    let offset = ptr::read_unaligned((col_addr + 4) as usize as *const u32);
    let cd_offset = ptr::read_unaligned((col_addr + 8) as usize as *const u32);
    let p_chd_rva = ptr::read_unaligned((col_addr + 16) as usize as *const u32);
    let p_self_rva = ptr::read_unaligned((col_addr + 20) as usize as *const u32);
    let Some(image_base) = col_addr.checked_sub(u64::from(p_self_rva)) else {
        return 0;
    };
    let Some(mut complete_obj) = inptr.checked_sub(u64::from(offset)) else {
        return 0;
    };
    if cd_offset != 0 {
        let Some(cd_ptr) = inptr.checked_sub(u64::from(cd_offset)) else {
            return 0;
        };
        let disp = ptr::read_unaligned(cd_ptr as usize as *const i32);
        complete_obj = (complete_obj as i64).wrapping_sub(i64::from(disp)) as u64;
    }
    let Some(chd_addr) = image_base.checked_add(u64::from(p_chd_rva)) else {
        return 0;
    };
    if !is_range_in_guest_ranges(image_ranges, chd_addr, 16) {
        return 0;
    }
    let num_bases = ptr::read_unaligned((chd_addr + 8) as usize as *const u32);
    let p_bca_rva = ptr::read_unaligned((chd_addr + 12) as usize as *const u32);
    let Some(bca_addr) = image_base.checked_add(u64::from(p_bca_rva)) else {
        return 0;
    };
    let count = num_bases.min(512);
    if !is_range_in_guest_ranges(image_ranges, bca_addr, u64::from(count) * 4) {
        return 0;
    }
    for i in 0..count {
        let bcd_rva = ptr::read_unaligned((bca_addr + u64::from(i) * 4) as usize as *const u32);
        let Some(bcd_addr) = image_base.checked_add(u64::from(bcd_rva)) else {
            continue;
        };
        if !is_range_in_guest_ranges(image_ranges, bcd_addr, 24) {
            continue;
        }
        let bcd_td_rva = ptr::read_unaligned(bcd_addr as usize as *const u32);
        let Some(bcd_td_addr) = image_base.checked_add(u64::from(bcd_td_rva)) else {
            continue;
        };
        let matched = if bcd_td_addr == target_type {
            true
        } else if let (Some(ref want), Some(got)) = (
            &target_name,
            read_type_descriptor_name(image_ranges, bcd_td_addr),
        ) {
            &got == want
        } else {
            false
        };
        if !matched {
            continue;
        }
        let bcd_attrs = ptr::read_unaligned((bcd_addr + 20) as usize as *const u32);
        // Skip ambiguous (0x02) or private/protected base entries (0x04 | 0x08).
        if (bcd_attrs & 0x0E) != 0 {
            continue;
        }
        let mdisp = ptr::read_unaligned((bcd_addr + 8) as usize as *const i32);
        let pdisp = ptr::read_unaligned((bcd_addr + 12) as usize as *const i32);
        let vdisp = ptr::read_unaligned((bcd_addr + 16) as usize as *const i32);
        let mut total_disp = i64::from(mdisp);
        if pdisp >= 0 {
            let vb_slot = (complete_obj as i64).wrapping_add(i64::from(pdisp)) as u64;
            if vb_slot < MIN_VALID_GUEST_ADDR {
                return 0;
            }
            let vbtable = ptr::read_unaligned(vb_slot as usize as *const u64);
            let vb_entry = (vbtable as i64).wrapping_add(i64::from(vdisp)) as u64;
            if !is_range_in_guest_ranges(image_ranges, vb_entry, 4) {
                return 0;
            }
            let voff = ptr::read_unaligned(vb_entry as usize as *const i32);
            total_disp = total_disp
                .wrapping_add(i64::from(pdisp))
                .wrapping_add(i64::from(voff));
        }
        return (complete_obj as i64).wrapping_add(total_disp) as u64;
    }
    0
}

pub(super) unsafe extern "win64" fn hle_rt_dynamic_cast(
    inptr: *mut c_void,
    vfdelta: i32,
    src_type: *mut c_void,
    target_type: *mut c_void,
    _is_reference: i32,
) -> *mut c_void {
    if inptr.is_null() || target_type.is_null() {
        return ptr::null_mut();
    }
    let Some(env) = LinuxExecEnv::get_env() else {
        return ptr::null_mut();
    };
    env.recorder.record_hle_call(
        "vcruntime140.dll",
        "__RTDynamicCast",
        HleCallDisposition::Handled,
    );
    let image_ranges: Vec<(u64, u64)> = {
        let mods = env
            .loaded_guest_modules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        mods.values().map(|m| (m.base_addr, m.image_size)).collect()
    };
    msvc_rtti_dynamic_cast_addr(
        inptr as usize as u64,
        vfdelta,
        src_type as usize as u64,
        target_type as usize as u64,
        &image_ranges,
    ) as usize as *mut c_void
}
