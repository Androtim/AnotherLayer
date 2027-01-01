//! Sandboxed pure-Rust Win64 HLE extensions (`gui_apps_batch8`) closing focused Win32,
//! UCRT/MSVCRT, Shell, Shlwapi, WinMM, CfgMgr32, Iphlpapi, D3D11/DInput8, DWM, and PSAPI
//! exports surfaced while bringing up unmodified strictly permissive Win64 desktop GUI
//! applications (including multi-DLL and 3D tools) on Linux Wayland for Entry #328.
//!
//! Zero external crates, zero host device/registry/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::gui_apps_batch7::hle_access;
use super::ole32::hle_co_task_mem_alloc;
use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::ffi::c_void;
use std::ptr;

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VALUE: usize = usize::MAX;

const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;

const ERROR_SUCCESS: u32 = 0;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_BUFFER_OVERFLOW: u32 = 111;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const APPMODEL_ERROR_NO_APPLICATION: i32 = 15703;

const CR_NO_SUCH_DEVNODE: u32 = 0x0D;
const MMSYSERR_INVALHANDLE: u32 = 5;
const NULLREGION: i32 = 1;
const CLR_WHITE: u32 = 0x00FF_FFFF;

// x64 FIXED_INFO_W2KSP1 size: 132+132+8+48+4+260+4+4+4 = 596 -> 8-byte aligned 600.
const FIXED_INFO_X64_SIZE: u32 = 600;
const CURSORINFO_X64_MIN_SIZE: u32 = 24;
const MAX_PATH_SCAN_UNITS: usize = 32_768;
const MAX_PIDL_HOPS: usize = 256;
const SCANF_EOF: i32 = -1;
const SCANF_SEEK_CUR: i32 = 1;
const SCANF_OPT_SECURECRT: u64 = 1;
const MAX_SCANF_FORMAT_BYTES: usize = 8_192;
const MAX_SCANF_TOKEN_BYTES: usize = 65_536;
const MAX_SCANF_FLOAT_BYTES: usize = 512;

static PROGRAM_PATH_A: &[u8] = b"app.exe\0";
static mut PROGRAM_PTR_CELL: *mut u8 = PROGRAM_PATH_A.as_ptr() as *mut u8;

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
macro_rules! b8_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! b8_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- msvcrt.dll / ucrtbase.dll ----

b8_abi_fn!(pub hle_findfirst(_filespec: *const u8, _fileinfo: *mut c_void) -> isize {
    -1
});

b8_abi_fn!(pub hle_findnext(_handle: isize, _fileinfo: *mut c_void) -> i32 {
    -1
});

b8_abi_fn!(pub hle_p_pgmptr() -> *mut *mut u8 {
    ptr::addr_of_mut!(PROGRAM_PTR_CELL)
});

b8_abi_fn!(pub hle_copysignf(x: f32, y: f32) -> f32 {
    x.copysign(y)
});

#[derive(Clone, Copy, PartialEq, Eq)]
enum VfScanLength {
    Default,
    Char,
    Short,
    Long,
    LongLong,
}

struct FileScanReader {
    stream: *mut c_void,
    unread: Vec<u8>,
    bytes_consumed: usize,
    hit_eof: bool,
    hit_error: bool,
    use_local_fallback: bool,
}

impl FileScanReader {
    fn new(stream: *mut c_void) -> Self {
        Self {
            stream,
            unread: Vec::new(),
            bytes_consumed: 0,
            hit_eof: false,
            hit_error: false,
            use_local_fallback: false,
        }
    }

    fn read_byte_raw(&mut self) -> Option<u8> {
        if let Some(b) = self.unread.pop() {
            return Some(b);
        }
        if self.hit_eof || self.hit_error {
            return None;
        }
        if !self.use_local_fallback {
            if let Some(hooks) = super::crt_gdi_ext::active_hooks() {
                match (hooks.stream_read_byte)(self.stream) {
                    super::crt_gdi_ext::CrtReadByte::Byte(b) => return Some(b),
                    super::crt_gdi_ext::CrtReadByte::Eof => {
                        self.hit_eof = true;
                        return None;
                    }
                    super::crt_gdi_ext::CrtReadByte::Error => {
                        self.hit_error = true;
                        return None;
                    }
                    super::crt_gdi_ext::CrtReadByte::UnknownStream => {
                        self.use_local_fallback = true;
                    }
                }
            } else {
                self.use_local_fallback = true;
            }
        }
        let mut one = [0u8; 1];
        match super::default_os_ext()
            .crt_gdi
            .read_local_stream(self.stream, &mut one)
        {
            Some(1) => Some(one[0]),
            Some(_) => {
                self.hit_eof = true;
                None
            }
            None => {
                self.hit_error = true;
                None
            }
        }
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.read_byte_raw()?;
        self.bytes_consumed = self.bytes_consumed.saturating_add(1);
        Some(b)
    }

    fn peek_byte(&mut self) -> Option<u8> {
        let b = self.read_byte_raw()?;
        self.unread.push(b);
        Some(b)
    }

    fn unread_byte(&mut self, b: u8) {
        self.unread.push(b);
        self.bytes_consumed = self.bytes_consumed.saturating_sub(1);
    }

    fn unread_slice(&mut self, bytes: &[u8]) {
        for &b in bytes.iter().rev() {
            self.unread_byte(b);
        }
    }

    fn finish(self) {
        let n = self.unread.len();
        if n == 0 {
            return;
        }
        if let Ok(back) = i32::try_from(n) {
            // Rewind pushed-back lookahead bytes on seekable FILE* streams.
            // On non-seekable streams (e.g. stdin) fseek safely returns -1.
            unsafe {
                let _ = super::crt_gdi_ext::hle_crt_fseek(self.stream, -back, SCANF_SEEK_CUR);
            }
        }
    }
}

#[inline]
fn is_scanf_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

#[inline]
fn is_digit_in_radix(b: u8, radix: u32) -> bool {
    let val = match b {
        b'0'..=b'9' => u32::from(b - b'0'),
        b'a'..=b'z' => u32::from(b - b'a') + 10,
        b'A'..=b'Z' => u32::from(b - b'A') + 10,
        _ => return false,
    };
    val < radix
}

unsafe fn write_vfscanf_int(out: *mut c_void, val: i64, unsigned: bool, len: VfScanLength) {
    if !is_valid_mut_ptr(out) {
        return;
    }
    unsafe {
        match (len, unsigned) {
            (VfScanLength::Char, _) => ptr::write_unaligned(out.cast::<u8>(), val as u8),
            (VfScanLength::Short, _) => ptr::write_unaligned(out.cast::<u16>(), val as u16),
            // On Win64 LLP64, both `int` and `long` are 32-bit.
            (VfScanLength::Default | VfScanLength::Long, false) => {
                ptr::write_unaligned(out.cast::<i32>(), val as i32)
            }
            (VfScanLength::Default | VfScanLength::Long, true) => {
                ptr::write_unaligned(out.cast::<u32>(), val as u32)
            }
            (VfScanLength::LongLong, _) => ptr::write_unaligned(out.cast::<i64>(), val),
        }
    }
}

fn read_int_token(reader: &mut FileScanReader, radix_req: u32, max_w: usize) -> Option<i64> {
    if max_w == 0 {
        return None;
    }
    let mut buf = Vec::with_capacity(32);
    let first = reader.next_byte()?;
    buf.push(first);
    let mut radix = radix_req;
    let mut saw_digit = false;

    if first == b'-' || first == b'+' {
        if buf.len() >= max_w {
            reader.unread_slice(&buf);
            return None;
        }
        let Some(after_sign) = reader.next_byte() else {
            reader.unread_slice(&buf);
            return None;
        };
        buf.push(after_sign);
    }

    let num_start = if matches!(buf[0], b'-' | b'+') { 1 } else { 0 };
    let head = buf[num_start];

    if radix == 0 {
        if head == b'0' {
            if buf.len() < max_w {
                if let Some(p1) = reader.peek_byte() {
                    if matches!(p1, b'x' | b'X') {
                        let _ = reader.next_byte();
                        buf.push(p1);
                        if buf.len() < max_w {
                            if let Some(p2) = reader.peek_byte() {
                                if is_digit_in_radix(p2, 16) {
                                    radix = 16;
                                } else {
                                    let popped = buf.pop();
                                    if let Some(b) = popped {
                                        reader.unread_byte(b);
                                    }
                                    radix = 8;
                                    saw_digit = true;
                                }
                            } else {
                                let popped = buf.pop();
                                if let Some(b) = popped {
                                    reader.unread_byte(b);
                                }
                                radix = 8;
                                saw_digit = true;
                            }
                        } else {
                            let popped = buf.pop();
                            if let Some(b) = popped {
                                reader.unread_byte(b);
                            }
                            radix = 8;
                            saw_digit = true;
                        }
                    } else {
                        radix = 8;
                        saw_digit = true;
                    }
                } else {
                    radix = 8;
                    saw_digit = true;
                }
            } else {
                radix = 8;
                saw_digit = true;
            }
        } else {
            radix = 10;
            saw_digit = is_digit_in_radix(head, 10);
        }
    } else if radix == 16 && head == b'0' {
        saw_digit = true;
        if buf.len() < max_w {
            if let Some(p1) = reader.peek_byte() {
                if matches!(p1, b'x' | b'X') {
                    let _ = reader.next_byte();
                    buf.push(p1);
                    if buf.len() < max_w {
                        if let Some(p2) = reader.peek_byte() {
                            if !is_digit_in_radix(p2, 16) {
                                if let Some(b) = buf.pop() {
                                    reader.unread_byte(b);
                                }
                            }
                        } else if let Some(b) = buf.pop() {
                            reader.unread_byte(b);
                        }
                    } else if let Some(b) = buf.pop() {
                        reader.unread_byte(b);
                    }
                }
            }
        }
    } else {
        saw_digit = is_digit_in_radix(head, radix);
    }

    if !saw_digit && radix != 16 {
        reader.unread_slice(&buf);
        return None;
    }

    while buf.len() < max_w && buf.len() < MAX_SCANF_TOKEN_BYTES {
        let Some(b) = reader.peek_byte() else {
            break;
        };
        if !is_digit_in_radix(b, radix) {
            break;
        }
        let _ = reader.next_byte();
        buf.push(b);
    }

    match super::godot_batch4::scan_integer_token(&buf, radix_req) {
        Some((val, used)) => {
            if used < buf.len() {
                reader.unread_slice(&buf[used..]);
            }
            Some(val)
        }
        None => {
            reader.unread_slice(&buf);
            None
        }
    }
}

fn read_float_token(reader: &mut FileScanReader, max_w: usize) -> Option<f64> {
    if max_w == 0 {
        return None;
    }
    let limit = max_w.min(MAX_SCANF_FLOAT_BYTES);
    let mut buf = Vec::with_capacity(64);
    let first = reader.peek_byte()?;
    let mut idx = 0usize;

    // Optional leading sign.
    if matches!(first, b'+' | b'-') {
        let _ = reader.next_byte();
        buf.push(first);
        idx += 1;
        if idx >= limit {
            reader.unread_slice(&buf);
            return None;
        }
    }

    // Handle inf / infinity / nan (case-insensitive).
    if let Some(ch) = reader.peek_byte() {
        let lower = ch.to_ascii_lowercase();
        if lower == b'i' || lower == b'n' {
            let word: &[u8] = if lower == b'i' { b"inf" } else { b"nan" };
            let mut tmp = Vec::with_capacity(8);
            for &expected in word {
                if idx + tmp.len() >= limit {
                    break;
                }
                match reader.peek_byte() {
                    Some(b) if b.to_ascii_lowercase() == expected => {
                        let _ = reader.next_byte();
                        tmp.push(b);
                    }
                    _ => break,
                }
            }
            if tmp.len() == word.len() {
                buf.extend_from_slice(&tmp);
                if lower == b'i' {
                    let tail = b"inity";
                    for &expected in tail {
                        if buf.len() >= limit {
                            break;
                        }
                        match reader.peek_byte() {
                            Some(b) if b.to_ascii_lowercase() == expected => {
                                let _ = reader.next_byte();
                                buf.push(b);
                            }
                            _ => break,
                        }
                    }
                }
                let s = std::str::from_utf8(&buf).ok()?;
                if let Ok(v) = s.parse::<f64>() {
                    return Some(v);
                }
            } else {
                reader.unread_slice(&tmp);
            }
            reader.unread_slice(&buf);
            return None;
        }
    }

    let mut has_digits = false;
    while buf.len() < limit {
        let Some(b) = reader.peek_byte() else {
            break;
        };
        if !b.is_ascii_digit() {
            break;
        }
        let _ = reader.next_byte();
        buf.push(b);
        has_digits = true;
    }

    if buf.len() < limit {
        if let Some(b'.') = reader.peek_byte() {
            let _ = reader.next_byte();
            buf.push(b'.');
            while buf.len() < limit {
                let Some(b) = reader.peek_byte() else {
                    break;
                };
                if !b.is_ascii_digit() {
                    break;
                }
                let _ = reader.next_byte();
                buf.push(b);
                has_digits = true;
            }
        }
    }

    if !has_digits {
        reader.unread_slice(&buf);
        return None;
    }

    // Optional exponent part: [eE][+-]?[0-9]+
    if buf.len() < limit {
        if let Some(e @ (b'e' | b'E')) = reader.peek_byte() {
            let exp_mark = buf.len();
            let _ = reader.next_byte();
            buf.push(e);
            if buf.len() < limit {
                if let Some(sgn @ (b'+' | b'-')) = reader.peek_byte() {
                    let _ = reader.next_byte();
                    buf.push(sgn);
                }
            }
            let mut exp_digits = false;
            while buf.len() < limit {
                let Some(b) = reader.peek_byte() else {
                    break;
                };
                if !b.is_ascii_digit() {
                    break;
                }
                let _ = reader.next_byte();
                buf.push(b);
                exp_digits = true;
            }
            if !exp_digits {
                let tail = buf.split_off(exp_mark);
                reader.unread_slice(&tail);
            }
        }
    }

    let s = match std::str::from_utf8(&buf) {
        Ok(s) => s,
        Err(_) => {
            reader.unread_slice(&buf);
            return None;
        }
    };
    match s.parse::<f64>() {
        Ok(v) => Some(v),
        Err(_) => {
            reader.unread_slice(&buf);
            None
        }
    }
}

unsafe fn vfscanf_core(
    options: u64,
    stream: *mut c_void,
    format: *const u8,
    mut next_arg: impl FnMut() -> Option<u64>,
) -> i32 {
    if !is_valid_mut_ptr(stream) || !is_valid_ptr(format) {
        return SCANF_EOF;
    }
    let Some(fmt_bytes) = (unsafe { read_cstr_bytes_bounded(format, MAX_SCANF_FORMAT_BYTES) })
    else {
        return SCANF_EOF;
    };
    let secure_crt = (options & SCANF_OPT_SECURECRT) != 0;
    let mut reader = FileScanReader::new(stream);
    let mut fi = 0usize;
    let mut assigned = 0i32;
    let mut any_conversion = false;

    let result = loop {
        if fi >= fmt_bytes.len() {
            break assigned;
        }
        let fb = fmt_bytes[fi];
        if is_scanf_space(fb) {
            while fi < fmt_bytes.len() && is_scanf_space(fmt_bytes[fi]) {
                fi += 1;
            }
            while let Some(b) = reader.peek_byte() {
                if is_scanf_space(b) {
                    let _ = reader.next_byte();
                } else {
                    break;
                }
            }
            continue;
        }
        if fb != b'%' {
            let Some(b) = reader.peek_byte() else {
                break if assigned == 0 && !any_conversion {
                    SCANF_EOF
                } else {
                    assigned
                };
            };
            if b != fb {
                break assigned;
            }
            let _ = reader.next_byte();
            fi += 1;
            continue;
        }

        fi += 1;
        if fi >= fmt_bytes.len() {
            break assigned;
        }
        if fmt_bytes[fi] == b'%' {
            let Some(b) = reader.peek_byte() else {
                break if assigned == 0 && !any_conversion {
                    SCANF_EOF
                } else {
                    assigned
                };
            };
            if b != b'%' {
                break assigned;
            }
            let _ = reader.next_byte();
            fi += 1;
            continue;
        }

        let mut suppress = false;
        if fmt_bytes[fi] == b'*' {
            suppress = true;
            fi += 1;
        }

        let mut width: Option<usize> = None;
        while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_digit() {
            let cur = width.unwrap_or(0);
            width = Some(
                cur.saturating_mul(10)
                    .saturating_add(usize::from(fmt_bytes[fi] - b'0')),
            );
            fi += 1;
        }

        let mut len_mod = VfScanLength::Default;
        if fmt_bytes.get(fi..fi + 3) == Some(b"I64") {
            len_mod = VfScanLength::LongLong;
            fi += 3;
        } else if fmt_bytes.get(fi..fi + 3) == Some(b"I32") {
            len_mod = VfScanLength::Long;
            fi += 3;
        } else if fmt_bytes.get(fi..fi + 2) == Some(b"hh") {
            len_mod = VfScanLength::Char;
            fi += 2;
        } else if fmt_bytes.get(fi..fi + 2) == Some(b"ll") {
            len_mod = VfScanLength::LongLong;
            fi += 2;
        } else if fi < fmt_bytes.len() {
            match fmt_bytes[fi] {
                b'h' => {
                    len_mod = VfScanLength::Short;
                    fi += 1;
                }
                b'l' => {
                    len_mod = VfScanLength::Long;
                    fi += 1;
                }
                b'L' | b'z' | b't' | b'j' | b'I' => {
                    len_mod = VfScanLength::LongLong;
                    fi += 1;
                }
                _ => {}
            }
        }

        if fi >= fmt_bytes.len() {
            break assigned;
        }
        let spec = fmt_bytes[fi];
        fi += 1;

        if spec == b'n' {
            if !suppress {
                if let Some(raw_ptr) = next_arg() {
                    unsafe {
                        write_vfscanf_int(
                            raw_ptr as usize as *mut c_void,
                            reader.bytes_consumed as i64,
                            false,
                            len_mod,
                        );
                    }
                }
            }
            continue;
        }

        // Specifiers other than `%c` and `%[...]` skip leading whitespace.
        if !matches!(spec, b'c' | b'[') {
            while let Some(b) = reader.peek_byte() {
                if is_scanf_space(b) {
                    let _ = reader.next_byte();
                } else {
                    break;
                }
            }
        }

        if reader.peek_byte().is_none() {
            break if assigned == 0 && !any_conversion {
                SCANF_EOF
            } else {
                assigned
            };
        }
        any_conversion = true;
        let max_w = width.unwrap_or(MAX_SCANF_TOKEN_BYTES);

        match spec {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                let (radix, unsigned) = match spec {
                    b'd' => (10, false),
                    b'i' => (0, false),
                    b'u' => (10, true),
                    b'o' => (8, true),
                    b'x' | b'X' | b'p' => (16, true),
                    _ => (10, false),
                };
                let eff_len = if spec == b'p' {
                    VfScanLength::LongLong
                } else {
                    len_mod
                };
                let Some(val) = read_int_token(&mut reader, radix, max_w) else {
                    break assigned;
                };
                if !suppress {
                    let Some(raw_ptr) = next_arg() else {
                        break assigned;
                    };
                    unsafe {
                        write_vfscanf_int(raw_ptr as usize as *mut c_void, val, unsigned, eff_len);
                    }
                    assigned += 1;
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let Some(val) = read_float_token(&mut reader, max_w) else {
                    break assigned;
                };
                if !suppress {
                    let Some(raw_ptr) = next_arg() else {
                        break assigned;
                    };
                    let out = raw_ptr as usize as *mut c_void;
                    if is_valid_mut_ptr(out) {
                        unsafe {
                            if matches!(len_mod, VfScanLength::Long | VfScanLength::LongLong) {
                                ptr::write_unaligned(out.cast::<f64>(), val);
                            } else {
                                ptr::write_unaligned(out.cast::<f32>(), val as f32);
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b's' => {
                let mut token = Vec::new();
                while token.len() < max_w {
                    let Some(b) = reader.peek_byte() else {
                        break;
                    };
                    if is_scanf_space(b) {
                        break;
                    }
                    let _ = reader.next_byte();
                    token.push(b);
                }
                if token.is_empty() {
                    break assigned;
                }
                if !suppress {
                    let Some(raw_ptr) = next_arg() else {
                        break assigned;
                    };
                    let dst = raw_ptr as usize as *mut u8;
                    let max_copy = if secure_crt {
                        let Some(cap_raw) = next_arg() else {
                            break assigned;
                        };
                        let cap = (cap_raw as u32) as usize;
                        if cap == 0 || token.len() >= cap {
                            break assigned;
                        }
                        token.len()
                    } else {
                        token.len()
                    };
                    if is_valid_mut_ptr(dst) {
                        unsafe {
                            ptr::copy_nonoverlapping(token.as_ptr(), dst, max_copy);
                            *dst.add(max_copy) = 0;
                        }
                    }
                    assigned += 1;
                }
            }
            b'c' => {
                let count = width.unwrap_or(1);
                if count == 0 || count > MAX_SCANF_TOKEN_BYTES {
                    break assigned;
                }
                let mut token = Vec::with_capacity(count);
                while token.len() < count {
                    let Some(b) = reader.next_byte() else {
                        break;
                    };
                    token.push(b);
                }
                if token.len() < count {
                    reader.unread_slice(&token);
                    break if assigned == 0 { SCANF_EOF } else { assigned };
                }
                if !suppress {
                    let Some(raw_ptr) = next_arg() else {
                        break assigned;
                    };
                    let dst = raw_ptr as usize as *mut u8;
                    if secure_crt {
                        let Some(cap_raw) = next_arg() else {
                            break assigned;
                        };
                        let cap = (cap_raw as u32) as usize;
                        if cap < count {
                            break assigned;
                        }
                    }
                    if is_valid_mut_ptr(dst) {
                        unsafe {
                            ptr::copy_nonoverlapping(token.as_ptr(), dst, count);
                        }
                    }
                    assigned += 1;
                }
            }
            b'[' => {
                let Some((negate, table, next_fi)) =
                    super::godot_batch4::match_scanset(fmt_bytes, fi)
                else {
                    break assigned;
                };
                fi = next_fi;
                let mut token = Vec::new();
                while token.len() < max_w {
                    let Some(b) = reader.peek_byte() else {
                        break;
                    };
                    let in_set = table[usize::from(b)];
                    let ok = if negate { !in_set } else { in_set };
                    if !ok {
                        break;
                    }
                    let _ = reader.next_byte();
                    token.push(b);
                }
                if token.is_empty() {
                    break assigned;
                }
                if !suppress {
                    let Some(raw_ptr) = next_arg() else {
                        break assigned;
                    };
                    let dst = raw_ptr as usize as *mut u8;
                    let max_copy = if secure_crt {
                        let Some(cap_raw) = next_arg() else {
                            break assigned;
                        };
                        let cap = (cap_raw as u32) as usize;
                        if cap == 0 || token.len() >= cap {
                            break assigned;
                        }
                        token.len()
                    } else {
                        token.len()
                    };
                    if is_valid_mut_ptr(dst) {
                        unsafe {
                            ptr::copy_nonoverlapping(token.as_ptr(), dst, max_copy);
                            *dst.add(max_copy) = 0;
                        }
                    }
                    assigned += 1;
                }
            }
            _ => break assigned,
        }
    };

    reader.finish();
    result
}

unsafe fn read_cstr_bytes_bounded<'a>(ptr: *const u8, max_bytes: usize) -> Option<&'a [u8]> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    let mut len = 0usize;
    while len < max_bytes {
        let b = unsafe { ptr::read(ptr.add(len)) };
        if b == 0 {
            return Some(unsafe { std::slice::from_raw_parts(ptr, len) });
        }
        len += 1;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

b8_abi_fn!(pub hle_stdio_common_vfscanf(
    options: u64,
    stream: *mut c_void,
    format: *const u8,
    _locale: *mut c_void,
    arg_list: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(stream) || !is_valid_ptr(format) {
        return SCANF_EOF;
    }
    let slots = arg_list as *const u64;
    let mut arg_idx = 0usize;
    unsafe {
        vfscanf_core(options, stream, format, || {
            if !is_valid_ptr(slots) {
                return None;
            }
            let val = ptr::read_unaligned(slots.add(arg_idx));
            arg_idx += 1;
            Some(val)
        })
    }
});

b8_abi_fn!(pub hle_wcstoui64(nptr: *const u16, endptr: *mut *mut u16, base: i32) -> u64 {
    if !is_valid_ptr(nptr) {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr as *mut u16) };
        }
        return 0;
    }
    if base != 0 && !(2..=36).contains(&base) {
        if is_valid_mut_ptr(endptr) {
            unsafe { ptr::write_unaligned(endptr, nptr as *mut u16) };
        }
        return 0;
    }

    let mut i = 0usize;
    while i < MAX_PATH_SCAN_UNITS {
        let ch = unsafe { ptr::read_unaligned(nptr.add(i)) };
        if ch == b' ' as u16
            || ch == b'\t' as u16
            || ch == b'\n' as u16
            || ch == b'\r' as u16
            || ch == 0x0B
            || ch == 0x0C
        {
            i += 1;
        } else {
            break;
        }
    }

    let mut neg = false;
    let first = unsafe { ptr::read_unaligned(nptr.add(i)) };
    if first == b'-' as u16 {
        neg = true;
        i += 1;
    } else if first == b'+' as u16 {
        i += 1;
    }

    let mut radix = base as u32;
    let c0 = unsafe { ptr::read_unaligned(nptr.add(i)) };
    let c1 = if c0 != 0 {
        unsafe { ptr::read_unaligned(nptr.add(i + 1)) }
    } else {
        0
    };
    if (radix == 0 || radix == 16) && c0 == b'0' as u16 && (c1 == b'x' as u16 || c1 == b'X' as u16)
    {
        radix = 16;
        i += 2;
    } else if radix == 0 {
        radix = if c0 == b'0' as u16 { 8 } else { 10 };
    }

    let mut acc: u64 = 0;
    let mut overflow = false;
    let mut any_digit = false;
    let start_digits = i;
    while i < MAX_PATH_SCAN_UNITS {
        let ch = unsafe { ptr::read_unaligned(nptr.add(i)) };
        let digit = match ch {
            0x30..=0x39 => (ch - 0x30) as u32,
            0x41..=0x5A => (ch - 0x41 + 10) as u32,
            0x61..=0x7A => (ch - 0x61 + 10) as u32,
            _ => break,
        };
        if digit >= radix {
            break;
        }
        any_digit = true;
        match acc
            .checked_mul(radix as u64)
            .and_then(|v| v.checked_add(digit as u64))
        {
            Some(next) => acc = next,
            None => overflow = true,
        }
        i += 1;
    }

    let end_i = if any_digit {
        i
    } else if radix == 16 && start_digits >= 2 {
        // Consumed "0x" prefix without hex digits; C leaves endptr pointing at 'x' after '0'.
        start_digits - 1
    } else {
        0
    };
    if is_valid_mut_ptr(endptr) {
        let p = if any_digit || end_i > 0 {
            unsafe { nptr.add(end_i) as *mut u16 }
        } else {
            nptr as *mut u16
        };
        unsafe { ptr::write_unaligned(endptr, p) };
    }
    if overflow {
        u64::MAX
    } else if neg {
        acc.wrapping_neg()
    } else {
        acc
    }
});

// ---- kernel32.dll / kernelbase.dll ----

b8_abi_fn!(pub hle_get_current_app_user_model_id(
    length: *mut u32,
    _app_user_model_id: *mut u16,
) -> i32 {
    if is_valid_mut_ptr(length) {
        unsafe { ptr::write_unaligned(length, 0) };
    }
    APPMODEL_ERROR_NO_APPLICATION
});

b8_abi_fn!(pub hle_get_system_default_locale_name(
    locale_name: *mut u16,
    cch_locale_name: i32,
) -> i32 {
    const EN_US: [u16; 6] = [b'e' as u16, b'n' as u16, b'-' as u16, b'U' as u16, b'S' as u16, 0];
    if cch_locale_name == 0 {
        return EN_US.len() as i32;
    }
    if cch_locale_name < 0 || !is_valid_mut_ptr(locale_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (cch_locale_name as usize) < EN_US.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    for (idx, &unit) in EN_US.iter().enumerate() {
        unsafe { ptr::write_unaligned(locale_name.add(idx), unit) };
    }
    EN_US.len() as i32
});

b8_abi_fn!(pub hle_set_process_preferred_ui_languages(
    _flags: u32,
    _languages_buffer: *const u16,
    num_languages: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(num_languages) {
        unsafe { ptr::write_unaligned(num_languages, 0) };
    }
    1
});

b8_abi_fn!(pub hle_set_thread_information(
    _thread: *mut c_void,
    _info_class: u32,
    info: *const c_void,
    info_size: u32,
) -> i32 {
    if !is_valid_ptr(info) || info_size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    1
});

b8_abi_fn!(pub hle_set_process_working_set_size(
    _process: *mut c_void,
    _min_size: usize,
    _max_size: usize,
) -> i32 {
    1
});

unsafe fn read_ini_wstr(ptr: *const u16, max_units: usize) -> String {
    let mut out = Vec::new();
    for i in 0..max_units {
        let ch = unsafe { ptr::read_unaligned(ptr.add(i)) };
        if ch == 0 {
            break;
        }
        out.push(ch);
    }
    String::from_utf16_lossy(&out)
}

fn decode_ini_bytes(bytes: &[u8]) -> (String, bool) {
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        (String::from_utf16_lossy(&units), true)
    } else {
        (String::from_utf8_lossy(bytes).into_owned(), false)
    }
}

fn encode_ini_text(text: &str, utf16le: bool) -> Vec<u8> {
    if utf16le {
        let mut out = Vec::with_capacity(2 + text.len() * 2);
        out.extend_from_slice(&[0xFF, 0xFE]);
        for u in text.encode_utf16() {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out
    } else {
        text.as_bytes().to_vec()
    }
}

fn parse_section_header(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .map(str::trim)
}

fn strip_matching_quotes(val: &str) -> &str {
    let t = val.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

fn resolve_sandbox_ini_path(file_name: *const u16) -> Option<std::path::PathBuf> {
    if !is_valid_ptr(file_name) {
        return None;
    }
    let raw = unsafe { read_ini_wstr(file_name, MAX_PATH_SCAN_UNITS) };
    if raw.is_empty() {
        return None;
    }
    let (_, host_path) = super::default_os_ext()
        .bgfx_wgpu
        .resolve_sandbox_vfs_path(&raw)
        .ok()?;
    Some(host_path)
}

pub(super) unsafe fn write_ini_double_null_wstr(dst: *mut u16, cap: u32, items: &[String]) -> u32 {
    if !is_valid_mut_ptr(dst) || cap == 0 {
        return 0;
    }
    let cap_u = cap as usize;
    if cap_u == 1 {
        unsafe { ptr::write_unaligned(dst, 0) };
        return 0;
    }
    let mut pos = 0usize;
    let limit = cap_u - 1;
    let mut truncated = false;
    for item in items {
        let enc: Vec<u16> = item.encode_utf16().collect();
        if pos + enc.len() + 1 > limit {
            let rem = limit.saturating_sub(pos + 1);
            for (i, &u) in enc.iter().take(rem).enumerate() {
                unsafe { ptr::write_unaligned(dst.add(pos + i), u) };
            }
            pos += rem;
            unsafe { ptr::write_unaligned(dst.add(pos), 0) };
            pos += 1;
            truncated = true;
            break;
        }
        for (i, &u) in enc.iter().enumerate() {
            unsafe { ptr::write_unaligned(dst.add(pos + i), u) };
        }
        pos += enc.len();
        unsafe { ptr::write_unaligned(dst.add(pos), 0) };
        pos += 1;
    }
    unsafe { ptr::write_unaligned(dst.add(pos), 0) };
    if truncated {
        cap.saturating_sub(2)
    } else {
        pos as u32
    }
}

pub(super) unsafe fn write_ini_single_wstr(dst: *mut u16, cap: u32, value: &str) -> u32 {
    if !is_valid_mut_ptr(dst) || cap == 0 {
        return 0;
    }
    let limit = (cap as usize) - 1;
    let mut i = 0usize;
    for ch in value.encode_utf16() {
        if i >= limit {
            break;
        }
        unsafe { ptr::write_unaligned(dst.add(i), ch) };
        i += 1;
    }
    unsafe { ptr::write_unaligned(dst.add(i), 0) };
    i as u32
}

pub(super) fn read_ini_profile_string_w(
    app_name: *const u16,
    key_name: *const u16,
    file_name: *const u16,
) -> Option<IniReadResult> {
    let host_path = resolve_sandbox_ini_path(file_name)?;
    let bytes = std::fs::read(&host_path).ok()?;
    let (text, _) = decode_ini_bytes(&bytes);
    if !is_valid_ptr(app_name) {
        let mut sections = Vec::new();
        for line in text.lines() {
            if let Some(name) = parse_section_header(line) {
                if !name.is_empty()
                    && !sections
                        .iter()
                        .any(|s: &String| s.eq_ignore_ascii_case(name))
                {
                    sections.push(name.to_owned());
                }
            }
        }
        return Some(IniReadResult::List(sections));
    }
    let target_section = unsafe { read_ini_wstr(app_name, 1024) };
    let target_key = is_valid_ptr(key_name).then(|| unsafe { read_ini_wstr(key_name, 1024) });
    let mut in_section = false;
    let mut keys = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with('#') {
            continue;
        }
        if let Some(sec) = parse_section_header(trimmed) {
            in_section = sec.eq_ignore_ascii_case(target_section.trim());
            continue;
        }
        if !in_section {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let k_trim = k.trim();
        match target_key.as_deref() {
            None => {
                if !k_trim.is_empty()
                    && !keys.iter().any(|e: &String| e.eq_ignore_ascii_case(k_trim))
                {
                    keys.push(k_trim.to_owned());
                }
            }
            Some(wanted) => {
                if k_trim.eq_ignore_ascii_case(wanted.trim()) {
                    return Some(IniReadResult::Value(strip_matching_quotes(v).to_owned()));
                }
            }
        }
    }
    if target_key.is_none() {
        Some(IniReadResult::List(keys))
    } else {
        None
    }
}

pub(super) enum IniReadResult {
    Value(String),
    List(Vec<String>),
}

fn update_ini_text(
    existing: &str,
    section: &str,
    key: Option<&str>,
    value: Option<&str>,
) -> String {
    let section_trim = section.trim();
    let mut lines: Vec<String> = existing.lines().map(str::to_owned).collect();

    // Locate the matching section span: [start_idx .. end_idx)
    let mut sec_start: Option<usize> = None;
    let mut sec_end: usize = lines.len();
    for (idx, line) in lines.iter().enumerate() {
        if let Some(name) = parse_section_header(line) {
            if sec_start.is_some() {
                sec_end = idx;
                break;
            }
            if name.eq_ignore_ascii_case(section_trim) {
                sec_start = Some(idx);
            }
        }
    }

    match (key, value) {
        (None, _) => {
            if let Some(start) = sec_start {
                lines.drain(start..sec_end);
            }
        }
        (Some(raw_key), None) => {
            let key_trim = raw_key.trim();
            if let Some(start) = sec_start {
                let mut pos = start + 1;
                while pos < sec_end {
                    let t = lines[pos].trim();
                    if !t.starts_with(';') && !t.starts_with('#') {
                        if let Some((k, _)) = t.split_once('=') {
                            if k.trim().eq_ignore_ascii_case(key_trim) {
                                lines.remove(pos);
                                sec_end -= 1;
                                continue;
                            }
                        }
                    }
                    pos += 1;
                }
            }
        }
        (Some(raw_key), Some(val)) => {
            let key_trim = raw_key.trim();
            let formatted = format!("{key_trim}={val}");
            if let Some(start) = sec_start {
                let mut replaced = false;
                for line in &mut lines[start + 1..sec_end] {
                    let t = line.trim();
                    if t.starts_with(';') || t.starts_with('#') {
                        continue;
                    }
                    if let Some((k, _)) = t.split_once('=') {
                        if k.trim().eq_ignore_ascii_case(key_trim) {
                            *line = format!("{}={val}", k.trim());
                            replaced = true;
                            break;
                        }
                    }
                }
                if !replaced {
                    let mut insert_at = sec_end;
                    while insert_at > start + 1 && lines[insert_at - 1].trim().is_empty() {
                        insert_at -= 1;
                    }
                    lines.insert(insert_at, formatted);
                }
            } else {
                if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
                    lines.push(String::new());
                }
                lines.push(format!("[{section_trim}]"));
                lines.push(formatted);
            }
        }
    }

    if lines.is_empty() {
        String::new()
    } else {
        let mut out = lines.join("\r\n");
        out.push_str("\r\n");
        out
    }
}

b8_abi_fn!(pub hle_write_private_profile_string_w(
    app_name: *const u16,
    key_name: *const u16,
    string_val: *const u16,
    file_name: *const u16,
) -> i32 {
    if !is_valid_ptr(file_name) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !is_valid_ptr(app_name) {
        if !is_valid_ptr(key_name) && !is_valid_ptr(string_val) {
            set_last_error(ERROR_SUCCESS);
            return 1;
        }
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(host_path) = resolve_sandbox_ini_path(file_name) else {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    };
    let section = unsafe { read_ini_wstr(app_name, 1024) };
    let key = is_valid_ptr(key_name).then(|| unsafe { read_ini_wstr(key_name, 1024) });
    let val = is_valid_ptr(string_val).then(|| unsafe { read_ini_wstr(string_val, 32_768) });

    let (existing_text, utf16le) = match std::fs::read(&host_path) {
        Ok(bytes) => decode_ini_bytes(&bytes),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => (String::new(), false),
        Err(_) => {
            set_last_error(ERROR_ACCESS_DENIED);
            return 0;
        }
    };
    let updated = update_ini_text(&existing_text, &section, key.as_deref(), val.as_deref());
    if let Some(parent) = host_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if std::fs::write(&host_path, encode_ini_text(&updated, utf16le)).is_err() {
        set_last_error(ERROR_ACCESS_DENIED);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
});

b8_abi_fn!(pub hle_is_bad_read_ptr(lp: *const c_void, ucb: usize) -> i32 {
    if ucb == 0 {
        return 0;
    }
    if !is_valid_ptr(lp) {
        return 1;
    }
    0
});

b8_abi_fn!(pub hle_wait_for_threadpool_work_callbacks(
    _wk: *mut c_void,
    _cancel_pending: i32,
) -> () {
    // Sandboxed synchronous threadpool: no pending background callbacks remain.
});

b8_abi_fn!(pub hle_find_first_change_notification_w(
    _path_name: *const u16,
    _watch_subtree: i32,
    _notify_filter: u32,
) -> usize {
    set_last_error(ERROR_NOT_SUPPORTED);
    INVALID_HANDLE_VALUE
});

b8_abi_fn!(pub hle_find_next_change_notification(_handle: usize) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

b8_abi_fn!(pub hle_find_close_change_notification(_handle: usize) -> i32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
});

// ---- ole32.dll ----

b8_abi_fn!(pub hle_string_from_clsid(rclsid: *const Guid, lplpsz: *mut *mut u16) -> i32 {
    if !is_valid_ptr(rclsid) || !is_valid_mut_ptr(lplpsz) {
        if is_valid_mut_ptr(lplpsz) {
            unsafe { ptr::write_unaligned(lplpsz, ptr::null_mut()) };
        }
        return E_POINTER;
    }
    let g = unsafe { ptr::read_unaligned(rclsid) };
    let formatted = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}\0",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    );
    let byte_len = formatted.len() * 2;
    let buf = unsafe { hle_co_task_mem_alloc(byte_len) } as *mut u16;
    if buf.is_null() {
        unsafe { ptr::write_unaligned(lplpsz, ptr::null_mut()) };
        return E_OUTOFMEMORY;
    }
    for (idx, unit) in formatted.encode_utf16().enumerate() {
        unsafe { ptr::write_unaligned(buf.add(idx), unit) };
    }
    unsafe { ptr::write_unaligned(lplpsz, buf) };
    S_OK
});

// ---- shell32.dll / shlwapi.dll ----

b8_abi_fn!(pub hle_il_find_last_id(pidl: *const c_void) -> *const c_void {
    if !is_valid_ptr(pidl) {
        return ptr::null();
    }
    let mut cur = pidl as *const u8;
    let mut last = cur;
    for _ in 0..MAX_PIDL_HOPS {
        let cb = unsafe { ptr::read_unaligned(cur as *const u16) } as usize;
        if cb == 0 {
            break;
        }
        last = cur;
        if cb < 2 {
            break;
        }
        cur = unsafe { cur.add(cb) };
    }
    last as *const c_void
});

b8_abi_fn!(pub hle_sh_bind_to_object(
    _psf: *mut c_void,
    _pidl: *const c_void,
    _pbc: *mut c_void,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    }
    E_NOTIMPL
});

b8_abi_fn!(pub hle_sh_def_extract_icon_w(
    _psz_icon_file: *const u16,
    _index: i32,
    _flags: u32,
    phicon_large: *mut usize,
    phicon_small: *mut usize,
    _n_icon_size: u32,
) -> i32 {
    if is_valid_mut_ptr(phicon_large) {
        unsafe { ptr::write_unaligned(phicon_large, 0) };
    }
    if is_valid_mut_ptr(phicon_small) {
        unsafe { ptr::write_unaligned(phicon_small, 0) };
    }
    S_FALSE
});

b8_abi_fn!(pub hle_sh_create_shell_item(
    _pidl_parent: *const c_void,
    _psf_parent: *mut c_void,
    _pidl: *const c_void,
    ppsi: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppsi) {
        unsafe { ptr::write_unaligned(ppsi, ptr::null_mut()) };
    }
    E_NOTIMPL
});

b8_abi_fn!(pub hle_path_get_args_w(psz_path: *const u16) -> *const u16 {
    if !is_valid_ptr(psz_path) {
        return ptr::null();
    }
    let mut i = 0usize;
    let mut in_quotes = false;
    while i < MAX_PATH_SCAN_UNITS {
        let ch = unsafe { ptr::read_unaligned(psz_path.add(i)) };
        if ch == 0 {
            return unsafe { psz_path.add(i) };
        }
        if ch == b'"' as u16 {
            in_quotes = !in_quotes;
        } else if !in_quotes && (ch == b' ' as u16 || ch == b'\t' as u16) {
            while i < MAX_PATH_SCAN_UNITS {
                let ws = unsafe { ptr::read_unaligned(psz_path.add(i)) };
                if ws == b' ' as u16 || ws == b'\t' as u16 {
                    i += 1;
                } else {
                    break;
                }
            }
            return unsafe { psz_path.add(i) };
        }
        i += 1;
    }
    unsafe { psz_path.add(i) }
});

// ---- cfgmgr32.dll / winmm.dll / iphlpapi.dll / psapi.dll ----

b8_abi_fn!(pub hle_cm_request_device_eject_w(
    _dn_dev_inst: u32,
    p_veto_type: *mut u32,
    psz_veto_name: *mut u16,
    ul_name_length: u32,
    _ul_flags: u32,
) -> u32 {
    if is_valid_mut_ptr(p_veto_type) {
        unsafe { ptr::write_unaligned(p_veto_type, 0) };
    }
    if is_valid_mut_ptr(psz_veto_name) && ul_name_length > 0 {
        unsafe { ptr::write_unaligned(psz_veto_name, 0) };
    }
    CR_NO_SUCH_DEVNODE
});

b8_abi_fn!(pub hle_wave_in_stop(_hwi: usize) -> u32 {
    MMSYSERR_INVALHANDLE
});

b8_abi_fn!(pub hle_get_network_params(p_fixed_info: *mut c_void, p_out_buf_len: *mut u32) -> u32 {
    if !is_valid_mut_ptr(p_out_buf_len) {
        return ERROR_INVALID_PARAMETER;
    }
    let avail = unsafe { ptr::read_unaligned(p_out_buf_len) };
    if !is_valid_mut_ptr(p_fixed_info) || avail < FIXED_INFO_X64_SIZE {
        unsafe { ptr::write_unaligned(p_out_buf_len, FIXED_INFO_X64_SIZE) };
        return ERROR_BUFFER_OVERFLOW;
    }
    unsafe { ptr::write_bytes(p_fixed_info as *mut u8, 0, FIXED_INFO_X64_SIZE as usize) };
    let host = b"localhost\0";
    unsafe { ptr::copy_nonoverlapping(host.as_ptr(), p_fixed_info as *mut u8, host.len()) };
    unsafe { ptr::write_unaligned(p_out_buf_len, FIXED_INFO_X64_SIZE) };
    ERROR_SUCCESS
});

b8_abi_fn!(pub hle_empty_working_set(_process: usize) -> i32 {
    1
});

// ---- user32.dll / gdi32.dll / dwmapi.dll ----

b8_abi_fn!(pub hle_get_window_rgn_box(_hwnd: usize, lprc: *mut i32) -> i32 {
    if is_valid_mut_ptr(lprc) {
        unsafe { ptr::write_bytes(lprc as *mut u8, 0, 16) };
    }
    NULLREGION
});

b8_abi_fn!(pub hle_frame_rect(hdc: usize, lprc: *const i32, hbr: usize) -> i32 {
    if hdc == 0 || hbr == 0 || !is_valid_ptr(lprc) {
        return 0;
    }
    1
});

b8_abi_fn!(pub hle_get_cursor_info(pci: *mut u8) -> i32 {
    if !is_valid_mut_ptr(pci) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let cb_size = unsafe { ptr::read_unaligned(pci as *const u32) };
    if cb_size < CURSORINFO_X64_MIN_SIZE {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { ptr::write_bytes(pci, 0, CURSORINFO_X64_MIN_SIZE as usize) };
    unsafe { ptr::write_unaligned(pci as *mut u32, cb_size) };
    1
});

b8_abi_fn!(pub hle_animate_window(_hwnd: usize, _time: u32, _flags: u32) -> i32 {
    1
});

b8_abi_fn!(pub hle_close_desktop(_hdesktop: usize) -> i32 {
    1
});

b8_abi_fn!(pub hle_get_thread_desktop(_thread_id: u32) -> usize {
    0
});

b8_abi_fn!(pub hle_open_input_desktop(_flags: u32, _inherit: i32, _desired_access: u32) -> usize {
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

b8_abi_fn!(pub hle_lock_work_station() -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
});

b8_abi_fn!(pub hle_get_current_object(_hdc: usize, _obj_type: u32) -> usize {
    0
});

b8_abi_fn!(pub hle_set_bk_color(hdc: usize, color: u32) -> u32 {
    if hdc == 0 {
        return CLR_WHITE;
    }
    super::godot_batch4::set_dc_bk_color(hdc, color)
});

b8_abi_fn!(pub hle_reset_dc_w(hdc: usize, _lpdm: *const c_void) -> usize {
    hdc
});

b8_abi_fn!(pub hle_set_text_align(_hdc: usize, _align: u32) -> u32 {
    0
});

b8_abi_fn!(pub hle_dwm_def_window_proc(
    _hwnd: usize,
    _msg: u32,
    _wparam: usize,
    _lparam: isize,
    pl_result: *mut isize,
) -> i32 {
    if is_valid_mut_ptr(pl_result) {
        unsafe { ptr::write_unaligned(pl_result, 0) };
    }
    0
});

// ---- d3d11.dll / dinput8.dll ----

b8_abi_fn!(pub hle_create_direct3d11_device_from_dxgi_device(
    _dxgi_device: *mut c_void,
    graphics_device: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(graphics_device) {
        unsafe { ptr::write_unaligned(graphics_device, ptr::null_mut()) };
    }
    E_NOTIMPL
});

b8_abi_fn!(pub hle_direct_input8_create(
    _hinst: *mut c_void,
    _dw_version: u32,
    _riidltf: *const Guid,
    ppv_out: *mut *mut c_void,
    _punk_outer: *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv_out) {
        unsafe { ptr::write_unaligned(ppv_out, ptr::null_mut()) };
    }
    E_NOTIMPL
});

// ---- Dispatch tables ----

/// Classifies exports owned by `gui_apps_batch8`.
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
        // msvcrt.dll / ucrtbase.dll
        ("msvcrt.dll", "_access") => hle_access as *const () as usize,
        ("msvcrt.dll", "_findfirst") => hle_findfirst as *const () as usize,
        ("msvcrt.dll", "_findnext") => hle_findnext as *const () as usize,
        ("msvcrt.dll" | "ucrtbase.dll", "_wcstoui64") => hle_wcstoui64 as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "__p__pgmptr") => hle_p_pgmptr as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "copysignf") => hle_copysignf as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "__stdio_common_vfscanf") => {
            hle_stdio_common_vfscanf as *const () as usize
        }
        // kernel32.dll / kernelbase.dll
        ("kernel32.dll" | "kernelbase.dll", "GetCurrentApplicationUserModelId") => {
            hle_get_current_app_user_model_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "GetSystemDefaultLocaleName") => {
            hle_get_system_default_locale_name as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetProcessPreferredUILanguages") => {
            hle_set_process_preferred_ui_languages as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetThreadInformation") => {
            hle_set_thread_information as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetProcessWorkingSetSize") => {
            hle_set_process_working_set_size as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WritePrivateProfileStringW") => {
            hle_write_private_profile_string_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "IsBadReadPtr") => {
            hle_is_bad_read_ptr as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "WaitForThreadpoolWorkCallbacks") => {
            hle_wait_for_threadpool_work_callbacks as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindFirstChangeNotificationW") => {
            hle_find_first_change_notification_w as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindNextChangeNotification") => {
            hle_find_next_change_notification as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "FindCloseChangeNotification") => {
            hle_find_close_change_notification as *const () as usize
        }
        // ole32.dll
        ("ole32.dll", "StringFromCLSID") => hle_string_from_clsid as *const () as usize,
        // shell32.dll / shlwapi.dll
        ("shell32.dll", "ILFindLastID") => hle_il_find_last_id as *const () as usize,
        ("shell32.dll", "SHBindToObject") => hle_sh_bind_to_object as *const () as usize,
        ("shell32.dll", "SHDefExtractIconW") => hle_sh_def_extract_icon_w as *const () as usize,
        ("shell32.dll", "SHCreateShellItem") => hle_sh_create_shell_item as *const () as usize,
        ("shlwapi.dll", "PathGetArgsW") => hle_path_get_args_w as *const () as usize,
        // cfgmgr32.dll / winmm.dll / iphlpapi.dll / psapi.dll
        ("cfgmgr32.dll", "CM_Request_Device_EjectW") => {
            hle_cm_request_device_eject_w as *const () as usize
        }
        ("winmm.dll", "waveInStop") => hle_wave_in_stop as *const () as usize,
        ("iphlpapi.dll", "GetNetworkParams") => hle_get_network_params as *const () as usize,
        ("psapi.dll", "EmptyWorkingSet") => hle_empty_working_set as *const () as usize,
        // user32.dll / gdi32.dll / dwmapi.dll
        ("user32.dll", "GetWindowRgnBox") => hle_get_window_rgn_box as *const () as usize,
        ("user32.dll", "FrameRect") => hle_frame_rect as *const () as usize,
        ("user32.dll", "GetCursorInfo") => hle_get_cursor_info as *const () as usize,
        ("user32.dll", "AnimateWindow") => hle_animate_window as *const () as usize,
        ("user32.dll", "CloseDesktop") => hle_close_desktop as *const () as usize,
        ("user32.dll", "GetThreadDesktop") => hle_get_thread_desktop as *const () as usize,
        ("user32.dll", "OpenInputDesktop") => hle_open_input_desktop as *const () as usize,
        ("user32.dll", "LockWorkStation") => hle_lock_work_station as *const () as usize,
        ("gdi32.dll", "GetCurrentObject") => hle_get_current_object as *const () as usize,
        ("gdi32.dll", "SetBkColor") => hle_set_bk_color as *const () as usize,
        ("gdi32.dll", "ResetDCW") => hle_reset_dc_w as *const () as usize,
        ("gdi32.dll", "SetTextAlign") => hle_set_text_align as *const () as usize,
        ("dwmapi.dll", "DwmDefWindowProc") => hle_dwm_def_window_proc as *const () as usize,
        // d3d11.dll / dinput8.dll
        ("d3d11.dll", "CreateDirect3D11DeviceFromDXGIDevice") => {
            hle_create_direct3d11_device_from_dxgi_device as *const () as usize
        }
        ("dinput8.dll", "DirectInput8Create") => hle_direct_input8_create as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::super::ole32::hle_co_task_mem_free;
    use super::*;

    #[test]
    fn entry328_gui_exports_behave_safely() {
        unsafe {
            assert_eq!(hle_findfirst(ptr::null(), ptr::null_mut()), -1);
            assert_eq!(hle_findnext(-1, ptr::null_mut()), -1);
            let pgm = hle_p_pgmptr();
            assert!(!pgm.is_null() && !(*pgm).is_null());
            assert_eq!(hle_copysignf(3.5, -1.0), -3.5);
            assert_eq!(hle_copysignf(-2.0, 4.0), 2.0);
            assert_eq!(
                hle_stdio_common_vfscanf(
                    0,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                SCANF_EOF
            );

            // _wcstoui64 parsing
            let hex_s: Vec<u16> = "  0x1f!".encode_utf16().chain(Some(0)).collect();
            let mut end: *mut u16 = ptr::null_mut();
            assert_eq!(hle_wcstoui64(hex_s.as_ptr(), &mut end, 0), 0x1F);
            assert_eq!(*end, b'!' as u16);

            let neg_s: Vec<u16> = "-1".encode_utf16().chain(Some(0)).collect();
            assert_eq!(hle_wcstoui64(neg_s.as_ptr(), ptr::null_mut(), 10), u64::MAX);

            // Locale & app model
            let mut len = 9u32;
            assert_eq!(
                hle_get_current_app_user_model_id(&mut len, ptr::null_mut()),
                APPMODEL_ERROR_NO_APPLICATION
            );
            assert_eq!(len, 0);

            assert_eq!(hle_get_system_default_locale_name(ptr::null_mut(), 0), 6);
            let mut loc = [0u16; 8];
            assert_eq!(hle_get_system_default_locale_name(loc.as_mut_ptr(), 8), 6);
            assert_eq!(String::from_utf16_lossy(&loc[..5]), "en-US");

            let mut nlang = 5u32;
            assert_eq!(
                hle_set_process_preferred_ui_languages(0, ptr::null(), &mut nlang),
                1
            );
            assert_eq!(nlang, 0);

            let dummy = 1u32;
            assert_eq!(
                hle_set_thread_information(
                    ptr::null_mut(),
                    0,
                    &dummy as *const u32 as *const c_void,
                    4
                ),
                1
            );
            assert_eq!(
                hle_set_thread_information(ptr::null_mut(), 0, ptr::null(), 0),
                0
            );
            assert_eq!(hle_set_process_working_set_size(ptr::null_mut(), 0, 0), 1);
            assert_eq!(
                hle_write_private_profile_string_w(
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null()
                ),
                0
            );
            assert_eq!(hle_is_bad_read_ptr(ptr::null(), 0), 0);
            assert_eq!(hle_is_bad_read_ptr(ptr::null(), 4), 1);
            assert_eq!(
                hle_is_bad_read_ptr(&dummy as *const u32 as *const c_void, 4),
                0
            );
            hle_wait_for_threadpool_work_callbacks(ptr::null_mut(), 0);
            assert_eq!(
                hle_find_first_change_notification_w(ptr::null(), 0, 0),
                INVALID_HANDLE_VALUE
            );
            assert_eq!(hle_find_next_change_notification(1), 0);
            assert_eq!(hle_find_close_change_notification(1), 0);

            // StringFromCLSID
            let guid = Guid::new(
                0x1234_5678,
                0x9ABC,
                0xDEF0,
                [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
            );
            let mut clsid_str: *mut u16 = ptr::null_mut();
            assert_eq!(hle_string_from_clsid(&guid, &mut clsid_str), S_OK);
            assert!(!clsid_str.is_null());
            let mut chars = Vec::new();
            let mut k = 0;
            loop {
                let u = *clsid_str.add(k);
                if u == 0 {
                    break;
                }
                chars.push(u);
                k += 1;
            }
            assert_eq!(
                String::from_utf16_lossy(&chars),
                "{12345678-9ABC-DEF0-1122-334455667788}"
            );
            hle_co_task_mem_free(clsid_str as *mut c_void);

            // ILFindLastID
            let mut pidl = [0u8; 12];
            pidl[0..2].copy_from_slice(&4u16.to_le_bytes());
            pidl[4..6].copy_from_slice(&6u16.to_le_bytes());
            pidl[10..12].copy_from_slice(&0u16.to_le_bytes());
            let last = hle_il_find_last_id(pidl.as_ptr() as *const c_void);
            assert_eq!(last as usize, pidl.as_ptr().add(4) as usize);

            // PathGetArgsW
            let cmd: Vec<u16> = "\"C:\\My App\\app.exe\"  --flag\0".encode_utf16().collect();
            let args = hle_path_get_args_w(cmd.as_ptr());
            let mut arg_chars = Vec::new();
            let mut j = 0;
            while *args.add(j) != 0 {
                arg_chars.push(*args.add(j));
                j += 1;
            }
            assert_eq!(String::from_utf16_lossy(&arg_chars), "--flag");

            // Shell / D3D11 / DInput8
            let mut out_ptr = 0x20000usize as *mut c_void;
            assert_eq!(
                hle_sh_bind_to_object(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    &mut out_ptr
                ),
                E_NOTIMPL
            );
            assert!(out_ptr.is_null());
            let mut h_lg = 7usize;
            let mut h_sm = 8usize;
            assert_eq!(
                hle_sh_def_extract_icon_w(ptr::null(), 0, 0, &mut h_lg, &mut h_sm, 0),
                S_FALSE
            );
            assert_eq!((h_lg, h_sm), (0, 0));
            out_ptr = 0x20000usize as *mut c_void;
            assert_eq!(
                hle_sh_create_shell_item(ptr::null(), ptr::null_mut(), ptr::null(), &mut out_ptr),
                E_NOTIMPL
            );
            assert!(out_ptr.is_null());
            out_ptr = 0x20000usize as *mut c_void;
            assert_eq!(
                hle_create_direct3d11_device_from_dxgi_device(ptr::null_mut(), &mut out_ptr),
                E_NOTIMPL
            );
            assert!(out_ptr.is_null());
            out_ptr = 0x20000usize as *mut c_void;
            assert_eq!(
                hle_direct_input8_create(
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    &mut out_ptr,
                    ptr::null_mut()
                ),
                E_NOTIMPL
            );
            assert!(out_ptr.is_null());

            // CfgMgr32 / WinMM / Iphlpapi / PSAPI
            let mut veto = 9u32;
            let mut vname = [b'x' as u16; 4];
            assert_eq!(
                hle_cm_request_device_eject_w(0, &mut veto, vname.as_mut_ptr(), 4, 0),
                CR_NO_SUCH_DEVNODE
            );
            assert_eq!((veto, vname[0]), (0, 0));
            assert_eq!(hle_wave_in_stop(1), MMSYSERR_INVALHANDLE);
            let mut buf_len = 16u32;
            assert_eq!(
                hle_get_network_params(ptr::null_mut(), &mut buf_len),
                ERROR_BUFFER_OVERFLOW
            );
            assert_eq!(buf_len, FIXED_INFO_X64_SIZE);
            let mut net_buf = vec![0xAAu8; FIXED_INFO_X64_SIZE as usize];
            assert_eq!(
                hle_get_network_params(net_buf.as_mut_ptr() as *mut c_void, &mut buf_len),
                ERROR_SUCCESS
            );
            assert_eq!(&net_buf[..10], b"localhost\0");
            assert_eq!(hle_empty_working_set(1), 1);

            // User32 / Gdi32 / DwmApi
            let mut rc = [5i32; 4];
            assert_eq!(hle_get_window_rgn_box(1, rc.as_mut_ptr()), NULLREGION);
            assert_eq!(rc, [0, 0, 0, 0]);
            assert_eq!(hle_frame_rect(1, rc.as_ptr(), 1), 1);
            let mut ci = [0u8; 24];
            ci[0..4].copy_from_slice(&24u32.to_le_bytes());
            assert_eq!(hle_get_cursor_info(ci.as_mut_ptr()), 1);
            assert_eq!(u32::from_le_bytes(ci[0..4].try_into().unwrap()), 24);
            assert_eq!(hle_animate_window(1, 0, 0), 1);
            assert_eq!(hle_close_desktop(1), 1);
            assert_eq!(hle_get_thread_desktop(1), 0);
            assert_eq!(hle_open_input_desktop(0, 0, 0), 0);
            assert_eq!(hle_lock_work_station(), 0);
            assert_eq!(hle_get_current_object(1, 1), 0);
            assert_eq!(hle_set_bk_color(1, 0), CLR_WHITE);
            assert_eq!(hle_reset_dc_w(0x1234, ptr::null()), 0x1234);
            assert_eq!(hle_set_text_align(1, 0), 0);
            let mut lres = 99isize;
            assert_eq!(hle_dwm_def_window_proc(1, 0, 0, 0, &mut lres), 0);
            assert_eq!(lres, 0);
        }
    }

    #[test]
    fn entry328_lookup_covers_all_exports() {
        for (dll, sym) in [
            ("msvcrt.dll", "_access"),
            ("msvcrt.dll", "_findfirst"),
            ("msvcrt.dll", "_findnext"),
            ("msvcrt.dll", "_wcstoui64"),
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
        ] {
            assert!(lookup_export(dll, sym).is_some(), "missing {dll}!{sym}");
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "bad classify {dll}!{sym}"
            );
        }
    }

    #[test]
    fn ini_profile_roundtrip_update_enumerate_and_delete() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let dir = std::env::temp_dir().join(format!(
            "al_w27_ini_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let vfs = std::sync::Arc::new(crate::vfs::VfsRouter::new(std::sync::Arc::new(
            std::sync::atomic::AtomicU64::new(0x5000_0000),
        )));
        vfs.mount_root("C:\\", &dir).expect("mount C:");
        super::super::default_os_ext().bgfx_wgpu.attach_vfs(vfs);

        let w = |s: &str| {
            s.encode_utf16()
                .chain(std::iter::once(0))
                .collect::<Vec<u16>>()
        };
        let ini_path = w("C:\\settings.ini");
        let sec_win = w("Window");
        let sec_win_lower = w("window");
        let sec_aud = w("Audio");
        let k_title = w("Title");
        let k_width = w("Width");
        let k_width_lower = w("width");
        let k_vol = w("Volume");
        let k_missing = w("Missing");
        let v_title = w("AnotherLayer Wave27");
        let v_width = w("1280");
        let v_width2 = w("1920");
        let v_vol = w("85");
        let v_def = w("DEFAULT_OK");

        unsafe {
            assert_eq!(
                hle_write_private_profile_string_w(
                    sec_win.as_ptr(),
                    k_title.as_ptr(),
                    v_title.as_ptr(),
                    ini_path.as_ptr()
                ),
                1
            );
            assert_eq!(
                hle_write_private_profile_string_w(
                    sec_win.as_ptr(),
                    k_width.as_ptr(),
                    v_width.as_ptr(),
                    ini_path.as_ptr()
                ),
                1
            );
            assert_eq!(
                hle_write_private_profile_string_w(
                    sec_aud.as_ptr(),
                    k_vol.as_ptr(),
                    v_vol.as_ptr(),
                    ini_path.as_ptr()
                ),
                1
            );

            // Update existing key in place
            assert_eq!(
                hle_write_private_profile_string_w(
                    sec_win_lower.as_ptr(),
                    k_width_lower.as_ptr(),
                    v_width2.as_ptr(),
                    ini_path.as_ptr()
                ),
                1
            );

            let mut buf = [0u16; 128];
            let n = super::super::human_cpp_batch2::hle_get_private_profile_string_w(
                sec_win.as_ptr(),
                k_title.as_ptr(),
                v_def.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                ini_path.as_ptr(),
            );
            assert_eq!(
                String::from_utf16_lossy(&buf[..n as usize]),
                "AnotherLayer Wave27"
            );

            let n2 = super::super::human_cpp_batch2::hle_get_private_profile_string_w(
                sec_win_lower.as_ptr(),
                k_width_lower.as_ptr(),
                v_def.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                ini_path.as_ptr(),
            );
            assert_eq!(String::from_utf16_lossy(&buf[..n2 as usize]), "1920");

            // Missing key falls back to default
            let n3 = super::super::human_cpp_batch2::hle_get_private_profile_string_w(
                sec_win.as_ptr(),
                k_missing.as_ptr(),
                v_def.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                ini_path.as_ptr(),
            );
            assert_eq!(String::from_utf16_lossy(&buf[..n3 as usize]), "DEFAULT_OK");

            // Enumerate sections
            let n_sec = super::super::human_cpp_batch2::hle_get_private_profile_string_w(
                ptr::null(),
                ptr::null(),
                v_def.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                ini_path.as_ptr(),
            );
            let joined_sec = String::from_utf16_lossy(&buf[..n_sec as usize]);
            assert_eq!(joined_sec, "Window\0Audio\0");

            // Enumerate keys inside Window
            let n_keys = super::super::human_cpp_batch2::hle_get_private_profile_string_w(
                sec_win.as_ptr(),
                ptr::null(),
                v_def.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                ini_path.as_ptr(),
            );
            let joined_keys = String::from_utf16_lossy(&buf[..n_keys as usize]);
            assert_eq!(joined_keys, "Title\0Width\0");

            // Delete single key
            assert_eq!(
                hle_write_private_profile_string_w(
                    sec_win.as_ptr(),
                    k_width.as_ptr(),
                    ptr::null(),
                    ini_path.as_ptr()
                ),
                1
            );
            let n_del = super::super::human_cpp_batch2::hle_get_private_profile_string_w(
                sec_win.as_ptr(),
                k_width.as_ptr(),
                v_def.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                ini_path.as_ptr(),
            );
            assert_eq!(
                String::from_utf16_lossy(&buf[..n_del as usize]),
                "DEFAULT_OK"
            );

            // Delete entire section
            assert_eq!(
                hle_write_private_profile_string_w(
                    sec_aud.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ini_path.as_ptr()
                ),
                1
            );
            let n_sec_del = super::super::human_cpp_batch2::hle_get_private_profile_string_w(
                sec_aud.as_ptr(),
                k_vol.as_ptr(),
                v_def.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                ini_path.as_ptr(),
            );
            assert_eq!(
                String::from_utf16_lossy(&buf[..n_sec_del as usize]),
                "DEFAULT_OK"
            );

            // Reject traversal path outside sandbox
            let bad_path = w("C:\\..\\escape.ini");
            assert_eq!(
                hle_write_private_profile_string_w(
                    sec_win.as_ptr(),
                    k_title.as_ptr(),
                    v_title.as_ptr(),
                    bad_path.as_ptr()
                ),
                0
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vfscanf_parses_ncnn_param_and_standard_specifiers() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let dir = std::env::temp_dir().join(format!(
            "al_entry858_vfscanf_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let vfs = std::sync::Arc::new(crate::vfs::VfsRouter::new(std::sync::Arc::new(
            std::sync::atomic::AtomicU64::new(0x5200_0000),
        )));
        vfs.mount_root("C:\\", &dir).expect("mount C:");
        super::super::default_os_ext().crt_gdi.attach_vfs(vfs);

        let open_temp = |name: &str, body: &[u8]| -> *mut c_void {
            let host = dir.join(name);
            std::fs::write(&host, body).expect("write fixture");
            let gpath = format!("C:\\{name}\0");
            let mode = b"rb\0";
            let mut fp: *mut c_void = ptr::null_mut();
            let rc = unsafe {
                super::super::crt_gdi_ext::hle_crt_fopen_s(&mut fp, gpath.as_ptr(), mode.as_ptr())
            };
            assert_eq!(rc, 0, "fopen_s failed for {name}");
            assert!(!fp.is_null());
            fp
        };

        let call_vfscanf = |opts: u64, fp: *mut c_void, fmt: &[u8], args: &mut [u64]| -> i32 {
            unsafe {
                hle_stdio_common_vfscanf(
                    opts,
                    fp,
                    fmt.as_ptr(),
                    ptr::null_mut(),
                    args.as_mut_ptr().cast::<c_void>(),
                )
            }
        };

        // 1. Real ncnn .param sequential parsing
        let param_body =
            b"7767517\n2 2\nInput data 0 1 data 0=4 1=4 2=1\nReLU relu1 1 1 data relu1\n";
        let fp = open_temp("tiny.param", param_body);
        let mut magic = 0i32;
        assert_eq!(
            call_vfscanf(0, fp, b"%d\0", &mut [&raw mut magic as u64]),
            1
        );
        assert_eq!(magic, 7767517);

        let (mut lc, mut bc) = (0i32, 0i32);
        assert_eq!(
            call_vfscanf(
                0,
                fp,
                b"%d %d\0",
                &mut [&raw mut lc as u64, &raw mut bc as u64]
            ),
            2
        );
        assert_eq!((lc, bc), (2, 2));

        let mut ltype = [0u8; 64];
        let mut lname = [0u8; 64];
        let (mut nbot, mut ntop) = (0i32, 0i32);
        let mut blob = [0u8; 64];
        assert_eq!(
            call_vfscanf(
                0,
                fp,
                b"%63s %63s %d %d %63s\0",
                &mut [
                    ltype.as_mut_ptr() as u64,
                    lname.as_mut_ptr() as u64,
                    &raw mut nbot as u64,
                    &raw mut ntop as u64,
                    blob.as_mut_ptr() as u64,
                ]
            ),
            5
        );
        assert_eq!(&ltype[..5], b"Input");
        assert_eq!(&lname[..4], b"data");
        assert_eq!((nbot, ntop), (0, 1));
        assert_eq!(&blob[..4], b"data");

        let (mut k0, mut v0) = (-1i32, -1i32);
        assert_eq!(
            call_vfscanf(
                0,
                fp,
                b"%d=%d\0",
                &mut [&raw mut k0 as u64, &raw mut v0 as u64]
            ),
            2
        );
        assert_eq!((k0, v0), (0, 4));
        super::super::default_os_ext()
            .crt_gdi
            .close_standalone_stream(fp);

        // 2. Integer bases, lengths, suppression, %n, literals, and floats
        let fp2 = open_temp(
            "specs.txt",
            b"-42 0x1A 077 255 FF 1234567890123 3.5 2.5e-2 -1.25e+3 skipme 7 100%\n",
        );
        let mut d_val = 0i32;
        let mut i_hex = 0i32;
        let mut i_oct = 0i32;
        let mut u_val = 0u32;
        let mut x_val = 0u32;
        let mut ll_val = 0i64;
        let mut f_val = 0.0f32;
        let mut g_val = 0.0f64;
        let mut e_val = 0.0f64;
        let mut hd_val = 0i16;
        let mut h_pct = 0u32;
        let mut n_pos = 0i32;
        let matched = call_vfscanf(
            0,
            fp2,
            b"%d %i %o %u %X %lld %f %lg %le %*s %hd %u%%%n\0",
            &mut [
                &raw mut d_val as u64,
                &raw mut i_hex as u64,
                &raw mut i_oct as u64,
                &raw mut u_val as u64,
                &raw mut x_val as u64,
                &raw mut ll_val as u64,
                &raw mut f_val as u64,
                &raw mut g_val as u64,
                &raw mut e_val as u64,
                &raw mut hd_val as u64,
                &raw mut h_pct as u64,
                &raw mut n_pos as u64,
            ],
        );
        assert_eq!(matched, 11);
        assert_eq!(d_val, -42);
        assert_eq!(i_hex, 0x1A);
        assert_eq!(i_oct, 0o77);
        assert_eq!(u_val, 255);
        assert_eq!(x_val, 0xFF);
        assert_eq!(ll_val, 1_234_567_890_123);
        assert!((f_val - 3.5).abs() < 1e-6);
        assert!((g_val - 0.025).abs() < 1e-12);
        assert!((e_val - (-1250.0)).abs() < 1e-9);
        assert_eq!(hd_val, 7);
        assert_eq!(h_pct, 100);
        assert!(n_pos > 0);
        super::super::default_os_ext()
            .crt_gdi
            .close_standalone_stream(fp2);

        // 3. Width limits, %c, %[...], %zu, %ld, %hhd, and SECURECRT buffer sizes
        let fp3 = open_temp("width.txt", b"abcdef XY,42 99 -5");
        let mut s4 = [0u8; 8];
        let mut c2 = [0u8; 2];
        let mut scan = [0u8; 8];
        let mut zu_val = 0usize;
        let mut ld_val = 0i32;
        let mut hhd_val = 0i8;
        assert_eq!(
            call_vfscanf(
                0,
                fp3,
                b"%4s %2c%[^,],%zu %ld %hhd\0",
                &mut [
                    s4.as_mut_ptr() as u64,
                    c2.as_mut_ptr() as u64,
                    scan.as_mut_ptr() as u64,
                    &raw mut zu_val as u64,
                    &raw mut ld_val as u64,
                    &raw mut hhd_val as u64,
                ]
            ),
            6
        );
        assert_eq!(&s4[..5], b"abcd\0");
        assert_eq!(&c2, b"ef");
        assert_eq!(&scan[..4], b" XY\0");
        assert_eq!(zu_val, 42);
        assert_eq!(ld_val, 99);
        assert_eq!(hhd_val, -5);
        super::super::default_os_ext()
            .crt_gdi
            .close_standalone_stream(fp3);

        // 4. EOF, mismatch rewind, and SECURECRT clamping
        let fp_empty = open_temp("empty.txt", b"");
        let mut dummy = 0i32;
        assert_eq!(
            call_vfscanf(0, fp_empty, b"%d\0", &mut [&raw mut dummy as u64]),
            SCANF_EOF
        );
        super::super::default_os_ext()
            .crt_gdi
            .close_standalone_stream(fp_empty);

        let fp_mis = open_temp("mis.txt", b"hello");
        assert_eq!(
            call_vfscanf(0, fp_mis, b"%d\0", &mut [&raw mut dummy as u64]),
            0
        );
        let mut word = [0u8; 16];
        assert_eq!(
            call_vfscanf(
                SCANF_OPT_SECURECRT,
                fp_mis,
                b"%s\0",
                &mut [word.as_mut_ptr() as u64, 16]
            ),
            1
        );
        assert_eq!(&word[..6], b"hello\0");
        // Secure CRT rejects buffer that is too small without overflowing
        let fp_too_small = open_temp("small.txt", b"overflow");
        let mut tiny = [0xCCu8; 4];
        assert_eq!(
            call_vfscanf(
                SCANF_OPT_SECURECRT,
                fp_too_small,
                b"%s\0",
                &mut [tiny.as_mut_ptr() as u64, 4]
            ),
            0
        );
        assert_eq!(tiny, [0xCC; 4]);
        super::super::default_os_ext()
            .crt_gdi
            .close_standalone_stream(fp_mis);
        super::super::default_os_ext()
            .crt_gdi
            .close_standalone_stream(fp_too_small);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
