//! Sandboxed pure-Rust Linux POSIX PTY bridge backing Win32 ConPTY APIs
//! (`CreatePseudoConsole`, `ResizePseudoConsole`, `ClosePseudoConsole`, and
//! `CreateProcessW` with `PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE`).
//!
//! Uses only `std` and raw Linux libc PTY declarations with zero external crates.
// Spec: https://learn.microsoft.com/en-us/windows/console/creating-a-pseudoconsole-session
// Spec: https://pubs.opengroup.org/onlinepubs/9699919799/functions/posix_openpt.html

use std::path::{Path, PathBuf};

/// Win32 `PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE` attribute identifier.
pub const PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE: usize = 0x0002_0016;

/// Win32 `EXTENDED_STARTUPINFO_PRESENT` creation flag for `CreateProcessW`.
pub const EXTENDED_STARTUPINFO_PRESENT: u32 = 0x0008_0000;

/// Win32 `PSEUDOCONSOLE_INHERIT_CURSOR` flag.
pub const PSEUDOCONSOLE_INHERIT_CURSOR: u32 = 0x0000_0001;

/// Win32 `PSEUDOCONSOLE_RESIZE_QUIRK` flag.
pub const PSEUDOCONSOLE_RESIZE_QUIRK: u32 = 0x0000_0002;

/// Win32 `PSEUDOCONSOLE_WIN32_INPUT_MODE` flag.
pub const PSEUDOCONSOLE_WIN32_INPUT_MODE: u32 = 0x0000_0004;

/// Win32 `PSEUDOCONSOLE_PASSTHROUGH_MODE` flag.
pub const PSEUDOCONSOLE_PASSTHROUGH_MODE: u32 = 0x0000_0008;

/// Maximum terminal column or row dimension accepted by `LinuxPty::open` / `resize`.
pub const MAX_CONPTY_DIM: i16 = 4096;
/// Maximum raw Win32 command-line byte length accepted by `parse_win32_command_line`.
pub const MAX_CONPTY_CMD_LEN: usize = 32 * 1024;
/// Maximum executable path byte length accepted by `resolve_conpty_command`.
pub const MAX_CONPTY_PATH_LEN: usize = 4096;
/// Maximum number of argv entries accepted for ConPTY execution.
pub const MAX_CONPTY_ARGS: usize = 1024;
/// Maximum cumulative byte length across all argv entries.
pub const MAX_CONPTY_ARG_BYTES: usize = 32 * 1024;

/// Validates ConPTY dimensions are strictly positive and within [`MAX_CONPTY_DIM`].
#[must_use]
pub const fn sanitize_conpty_dims(cols: i16, rows: i16) -> Option<(i16, i16)> {
    if cols >= 1 && cols <= MAX_CONPTY_DIM && rows >= 1 && rows <= MAX_CONPTY_DIM {
        Some((cols, rows))
    } else {
        None
    }
}

/// Parses a Win32 application name and command line into an argv list.
#[must_use]
pub fn parse_win32_command_line(app_name: Option<&str>, cmd_line: Option<&str>) -> Vec<String> {
    let mut args = Vec::new();
    let raw = match (app_name, cmd_line) {
        (Some(app), Some(cmd)) if !cmd.trim().is_empty() => {
            if app.len() > MAX_CONPTY_CMD_LEN
                || cmd.len() > MAX_CONPTY_CMD_LEN
                || app.contains('\0')
                || cmd.contains('\0')
            {
                return args;
            }
            let parsed = split_win32_args(cmd);
            if parsed.is_empty() {
                args.push(app.to_owned());
            } else {
                args.extend(parsed);
            }
            return args;
        }
        (Some(app), _) if !app.trim().is_empty() => app,
        (_, Some(cmd)) if !cmd.trim().is_empty() => cmd,
        _ => return args,
    };
    if raw.len() > MAX_CONPTY_CMD_LEN || raw.contains('\0') {
        return args;
    }
    split_win32_args(raw)
}

fn split_win32_args(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = input.chars().peekable();
    while let Some(&c) = chars.peek() {
        if out.len() >= MAX_CONPTY_ARGS {
            break;
        }
        if c.is_whitespace() {
            chars.next();
            continue;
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
    out
}

/// Validates that a ConPTY command targets an explicit, existing host executable path
/// without traversal, control characters, NUL bytes, oversized argv, or shell interpolation.
#[must_use]
pub fn resolve_conpty_command(argv: &[String]) -> Option<(PathBuf, Vec<String>)> {
    if argv.is_empty() || argv.len() > MAX_CONPTY_ARGS {
        return None;
    }
    let first = argv.first()?;
    if first.is_empty() || first.len() > MAX_CONPTY_PATH_LEN {
        return None;
    }
    if first.chars().any(char::is_control) {
        return None;
    }
    let mut total_arg_bytes = 0usize;
    for arg in argv {
        if arg.contains('\0') {
            return None;
        }
        total_arg_bytes = total_arg_bytes.checked_add(arg.len())?;
        if total_arg_bytes > MAX_CONPTY_ARG_BYTES {
            return None;
        }
    }
    let normalized = if first.starts_with('/') {
        first.clone()
    } else if first.starts_with('\\') {
        // Accept backslash-separated POSIX absolute paths only if the literal host path exists.
        first.replace('\\', "/")
    } else {
        return None;
    };
    if normalized.split('/').any(|seg| {
        let trimmed = seg.trim_end_matches(' ');
        trimmed == ".." || (trimmed.contains("..") && trimmed.trim_matches('.').is_empty())
    }) {
        return None;
    }
    let path = Path::new(&normalized);
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    Some((path.to_path_buf(), argv[1..].to_vec()))
}

#[cfg(target_os = "linux")]
mod imp {
    use std::ffi::{CStr, CString};
    use std::io;
    use std::os::raw::{c_char, c_int, c_short, c_ulong, c_ushort, c_void};
    use std::os::unix::io::RawFd;
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};

    const O_RDWR: c_int = 2;
    const O_NOCTTY: c_int = 0x100;
    const F_SETFD: c_int = 2;
    const FD_CLOEXEC: c_int = 1;
    const TIOCSCTTY: c_ulong = 0x540E;
    const TIOCGWINSZ: c_ulong = 0x5413;
    const TIOCSWINSZ: c_ulong = 0x5414;
    const POLLIN: c_short = 0x0001;
    const POLLERR: c_short = 0x0008;
    const POLLHUP: c_short = 0x0010;
    const POLLNVAL: c_short = 0x0020;
    const EINTR: c_int = 4;
    const EIO: c_int = 5;
    const EAGAIN: c_int = 11;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct WinSize {
        ws_row: c_ushort,
        ws_col: c_ushort,
        ws_xpixel: c_ushort,
        ws_ypixel: c_ushort,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PollFd {
        fd: c_int,
        events: c_short,
        revents: c_short,
    }

    extern "C" {
        fn posix_openpt(flags: c_int) -> c_int;
        fn grantpt(fd: c_int) -> c_int;
        fn unlockpt(fd: c_int) -> c_int;
        fn ptsname_r(fd: c_int, buf: *mut c_char, buflen: usize) -> c_int;
        fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
        fn setsid() -> c_int;
        fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
        fn __errno_location() -> *mut c_int;
    }

    #[inline]
    fn last_errno() -> c_int {
        // SAFETY: Linux glibc always exposes thread-local errno via `__errno_location`.
        unsafe { *__errno_location() }
    }

    /// Owned Linux POSIX pseudo-terminal master backed by `/dev/ptmx`.
    #[derive(Debug)]
    pub struct LinuxPty {
        master_fd: RawFd,
        slave_path: CString,
        closed: AtomicBool,
    }

    impl LinuxPty {
        /// Opens a new POSIX PTY master/slave pair initialized to `(cols, rows)`.
        pub fn open(cols: i16, rows: i16) -> Result<Self, i32> {
            let Some((cols, rows)) = super::sanitize_conpty_dims(cols, rows) else {
                return Err(22); // EINVAL
            };
            // SAFETY: Standard POSIX PTY allocation sequence.
            let master_fd = unsafe { posix_openpt(O_RDWR | O_NOCTTY) };
            if master_fd < 0 {
                return Err(last_errno());
            }
            // Ensure the master descriptor never leaks into spawned child processes.
            // SAFETY: Valid open descriptor.
            unsafe {
                let _ = fcntl(master_fd, F_SETFD, FD_CLOEXEC);
            }
            // SAFETY: Valid master descriptor from `posix_openpt`.
            if unsafe { grantpt(master_fd) } != 0 || unsafe { unlockpt(master_fd) } != 0 {
                let err = last_errno();
                unsafe {
                    let _ = close(master_fd);
                }
                return Err(err);
            }
            let mut buf = [0u8; 256];
            // SAFETY: `buf` is valid writable storage of `buf.len()` bytes.
            let rc = unsafe { ptsname_r(master_fd, buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
            if rc != 0 {
                unsafe {
                    let _ = close(master_fd);
                }
                return Err(rc);
            }
            let Ok(cstr) = CStr::from_bytes_until_nul(&buf) else {
                unsafe {
                    let _ = close(master_fd);
                }
                return Err(22);
            };
            let pty = Self {
                master_fd,
                slave_path: cstr.to_owned(),
                closed: AtomicBool::new(false),
            };
            pty.resize(cols, rows)?;
            Ok(pty)
        }

        /// Returns the slave PTY device path (for example `/dev/pts/4`).
        #[must_use]
        pub fn slave_path(&self) -> &str {
            self.slave_path.to_str().unwrap_or("")
        }

        /// Applies `TIOCSWINSZ` to the live PTY master descriptor.
        pub fn resize(&self, cols: i16, rows: i16) -> Result<(), i32> {
            let Some((cols, rows)) = super::sanitize_conpty_dims(cols, rows) else {
                return Err(22);
            };
            if self.closed.load(Ordering::Acquire) {
                return Err(9); // EBADF
            }
            let ws = WinSize {
                ws_row: rows as c_ushort,
                ws_col: cols as c_ushort,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            // SAFETY: `master_fd` is live while `closed` is false and `ws` is valid.
            if unsafe { ioctl(self.master_fd, TIOCSWINSZ, &raw const ws) } != 0 {
                return Err(last_errno());
            }
            Ok(())
        }

        /// Queries current `(cols, rows)` via `TIOCGWINSZ`.
        pub fn window_size(&self) -> Result<(i16, i16), i32> {
            if self.closed.load(Ordering::Acquire) {
                return Err(9);
            }
            let mut ws = WinSize::default();
            // SAFETY: `master_fd` is live while `closed` is false and `ws` is writable.
            if unsafe { ioctl(self.master_fd, TIOCGWINSZ, &raw mut ws) } != 0 {
                return Err(last_errno());
            }
            Ok((ws.ws_col as i16, ws.ws_row as i16))
        }

        /// Polls the PTY master descriptor for readability up to `timeout_ms`.
        /// Returns `Ok(true)` when data is ready, `Ok(false)` on timeout, or `Err(errno)`.
        pub fn poll_readable(&self, timeout_ms: i32) -> Result<bool, i32> {
            if self.closed.load(Ordering::Acquire) {
                return Ok(false);
            }
            let mut pfd = PollFd {
                fd: self.master_fd,
                events: POLLIN,
                revents: 0,
            };
            // SAFETY: Single valid `PollFd` entry.
            let rc = unsafe { poll(&raw mut pfd, 1, timeout_ms) };
            if rc < 0 {
                let err = last_errno();
                if err == EINTR {
                    return Ok(false);
                }
                return Err(err);
            }
            if rc == 0 {
                return Ok(false);
            }
            if (pfd.revents & POLLNVAL) != 0 {
                return Err(9);
            }
            Ok((pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0)
        }

        /// Reads up to `buf.len()` bytes from the PTY master.
        /// Maps Linux slave-hangup `EIO` cleanly to `Ok(0)` (EOF).
        pub fn read_master(&self, buf: &mut [u8]) -> Result<usize, i32> {
            if self.closed.load(Ordering::Acquire) || buf.is_empty() {
                return Ok(0);
            }
            loop {
                // SAFETY: `buf` is valid writable memory of `buf.len()` bytes.
                let n =
                    unsafe { read(self.master_fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
                if n >= 0 {
                    return Ok(n as usize);
                }
                let err = last_errno();
                if err == EINTR {
                    continue;
                }
                if err == EIO {
                    return Ok(0);
                }
                if err == EAGAIN {
                    return Ok(0);
                }
                return Err(err);
            }
        }

        /// Writes bytes into the PTY master (input to the attached child process).
        pub fn write_master(&self, buf: &[u8]) -> Result<usize, i32> {
            if self.closed.load(Ordering::Acquire) || buf.is_empty() {
                return Ok(0);
            }
            loop {
                // SAFETY: `buf` is valid readable memory of `buf.len()` bytes.
                let n = unsafe { write(self.master_fd, buf.as_ptr().cast::<c_void>(), buf.len()) };
                if n >= 0 {
                    return Ok(n as usize);
                }
                let err = last_errno();
                if err == EINTR {
                    continue;
                }
                return Err(err);
            }
        }

        /// Spawns `program` with `args` attached to this PTY's slave as controlling terminal
        /// and stdin/stdout/stderr.
        pub fn spawn_child(
            &self,
            program: &Path,
            args: &[String],
            cwd: Option<&Path>,
        ) -> io::Result<Child> {
            let slave_path = self.slave_path.clone();
            let mut cmd = Command::new(program);
            cmd.args(args);
            cmd.stdin(Stdio::null());
            cmd.stdout(Stdio::null());
            cmd.stderr(Stdio::null());
            cmd.env("TERM", "xterm-256color");
            cmd.env("COLORTERM", "truecolor");
            if let Some(dir) = cwd {
                if dir.is_dir() {
                    cmd.current_dir(dir);
                }
            }
            // SAFETY: Only async-signal-safe POSIX calls run inside `pre_exec` with no allocations.
            unsafe {
                cmd.pre_exec(move || {
                    if setsid() < 0 {
                        return Err(io::Error::from_raw_os_error(last_errno()));
                    }
                    let slave_fd = open(slave_path.as_ptr(), O_RDWR);
                    if slave_fd < 0 {
                        return Err(io::Error::from_raw_os_error(last_errno()));
                    }
                    let _ = ioctl(slave_fd, TIOCSCTTY, 0 as c_ulong);
                    if dup2(slave_fd, 0) < 0 || dup2(slave_fd, 1) < 0 || dup2(slave_fd, 2) < 0 {
                        let err = last_errno();
                        let _ = close(slave_fd);
                        return Err(io::Error::from_raw_os_error(err));
                    }
                    if slave_fd > 2 {
                        let _ = close(slave_fd);
                    }
                    Ok(())
                });
            }
            cmd.spawn()
        }

        /// Closes the PTY master descriptor idempotently.
        pub fn close(&self) {
            if !self.closed.swap(true, Ordering::AcqRel) {
                // SAFETY: `master_fd` is owned exclusively and closed exactly once.
                unsafe {
                    let _ = close(self.master_fd);
                }
            }
        }
    }

    impl Drop for LinuxPty {
        fn drop(&mut self) {
            self.close();
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use std::io;
    use std::path::Path;
    use std::process::Child;

    /// Non-Linux stub preserving identical API surface without host PTY side effects.
    #[derive(Debug)]
    pub struct LinuxPty {
        cols: std::sync::atomic::AtomicI16,
        rows: std::sync::atomic::AtomicI16,
    }

    impl LinuxPty {
        pub fn open(cols: i16, rows: i16) -> Result<Self, i32> {
            let Some((cols, rows)) = super::sanitize_conpty_dims(cols, rows) else {
                return Err(22);
            };
            Ok(Self {
                cols: std::sync::atomic::AtomicI16::new(cols),
                rows: std::sync::atomic::AtomicI16::new(rows),
            })
        }

        #[must_use]
        pub fn slave_path(&self) -> &str {
            ""
        }

        pub fn resize(&self, cols: i16, rows: i16) -> Result<(), i32> {
            let Some((cols, rows)) = super::sanitize_conpty_dims(cols, rows) else {
                return Err(22);
            };
            self.cols.store(cols, std::sync::atomic::Ordering::Release);
            self.rows.store(rows, std::sync::atomic::Ordering::Release);
            Ok(())
        }

        pub fn window_size(&self) -> Result<(i16, i16), i32> {
            Ok((
                self.cols.load(std::sync::atomic::Ordering::Acquire),
                self.rows.load(std::sync::atomic::Ordering::Acquire),
            ))
        }

        pub fn poll_readable(&self, _timeout_ms: i32) -> Result<bool, i32> {
            Ok(false)
        }

        pub fn read_master(&self, _buf: &mut [u8]) -> Result<usize, i32> {
            Ok(0)
        }

        pub fn write_master(&self, _buf: &[u8]) -> Result<usize, i32> {
            Ok(0)
        }

        pub fn spawn_child(
            &self,
            _program: &Path,
            _args: &[String],
            _cwd: Option<&Path>,
        ) -> io::Result<Child> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "POSIX PTY child spawn is only supported on Linux",
            ))
        }

        pub fn close(&self) {}
    }
}

pub use imp::LinuxPty;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conpty_parse_win32_command_line_handles_quotes() {
        let argv = parse_win32_command_line(
            None,
            Some(r#"/bin/sh -c "printf 'AnotherLayer Linux ConPTY OK\n'; sleep 1""#),
        );
        assert_eq!(
            argv,
            vec![
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "printf 'AnotherLayer Linux ConPTY OK\\n'; sleep 1".to_owned(),
            ]
        );
        let argv2 = parse_win32_command_line(Some("/bin/echo"), Some(""));
        assert_eq!(argv2, vec!["/bin/echo".to_owned()]);
        assert!(resolve_conpty_command(&[]).is_none());
        assert!(resolve_conpty_command(&["cmd.exe".to_owned()]).is_none());
        assert!(resolve_conpty_command(&["/bin/../bin/sh".to_owned()]).is_none());
        assert!(resolve_conpty_command(&["\\..\\etc\\passwd".to_owned()]).is_none());
        assert!(resolve_conpty_command(&["/bin/sh\0evil".to_owned()]).is_none());
        assert!(resolve_conpty_command(&["/bin/sh\n".to_owned()]).is_none());
        assert!(parse_win32_command_line(None, Some("/bin/sh\0arg")).is_empty());
        assert!(
            parse_win32_command_line(None, Some(&"a".repeat(MAX_CONPTY_CMD_LEN + 1))).is_empty()
        );
        assert!(sanitize_conpty_dims(0, 24).is_none());
        assert!(sanitize_conpty_dims(80, 0).is_none());
        assert!(sanitize_conpty_dims(-1, 24).is_none());
        assert!(sanitize_conpty_dims(i16::MAX, 24).is_none());
        assert!(sanitize_conpty_dims(80, i16::MAX).is_none());
        assert_eq!(sanitize_conpty_dims(80, 24), Some((80, 24)));
        assert_eq!(
            sanitize_conpty_dims(MAX_CONPTY_DIM, MAX_CONPTY_DIM),
            Some((MAX_CONPTY_DIM, MAX_CONPTY_DIM))
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn conpty_linux_pty_open_resize_and_echo() {
        let pty = LinuxPty::open(80, 24).expect("open POSIX PTY");
        assert!(pty.slave_path().starts_with("/dev/pts/"));
        assert_eq!(pty.window_size().unwrap(), (80, 24));
        pty.resize(120, 40).expect("resize POSIX PTY");
        assert_eq!(pty.window_size().unwrap(), (120, 40));

        let argv = vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "printf 'AL_CONPTY_OK\\n'".to_owned(),
        ];
        let (prog, args) = resolve_conpty_command(&argv).expect("resolve /bin/sh");
        let mut child = pty.spawn_child(&prog, &args, None).expect("spawn child");

        let mut collected = Vec::new();
        let mut buf = [0u8; 256];
        for _ in 0..40 {
            if pty.poll_readable(50).unwrap_or(false) {
                let n = pty.read_master(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                collected.extend_from_slice(&buf[..n]);
                if String::from_utf8_lossy(&collected).contains("AL_CONPTY_OK") {
                    break;
                }
            }
        }
        let _ = child.wait();
        let text = String::from_utf8_lossy(&collected);
        assert!(
            text.contains("AL_CONPTY_OK"),
            "expected AL_CONPTY_OK from PTY master, got: {text:?}"
        );
        pty.close();
        assert!(pty.resize(80, 24).is_err());
    }
}
