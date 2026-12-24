//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch22`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `bytecodealliance/wasm-micro-runtime` `WAMR-2.4.6` (`iwasm.exe`; Apache-2.0, C MSVC)
//! - `oven-sh/bun` `bun-v1.5.0` (`bun.exe`; MIT, Zig + C++ JavaScriptCore)
//! - `neovim/neovim` `v0.13.0` (`nvim.exe`, `lua51.dll`, `xxd.exe`, `tee.exe`; Apache-2.0, C + LuaJIT)
//! - `nats-io/nats-server` `v2.15.4` (`nats-server.exe`; Apache-2.0, Go)
//! - `kubernetes-sigs/kustomize` `v5.8.3` (`kustomize.exe`; Apache-2.0, Go)
//! - `cue-lang/cue` `v0.18.1` (`cue.exe`; Apache-2.0, Go)
//! - `google/go-jsonnet` `v0.22.0` (`jsonnet.exe`, `jsonnetfmt.exe`, `jsonnet-lint.exe`,
//!   `jsonnet-deps.exe`; Apache-2.0, Go)
//! - `sqlc-dev/sqlc` `v1.32.0` (`sqlc.exe`; MIT, Go)
//! - `open-policy-agent/opa` `v1.23.3` (`opa.exe`; Apache-2.0, Go)
//! - `stern/stern` `v1.35.0` (`stern.exe`; Apache-2.0, Go)
//!
//! Exports implemented here (17 total, zero duplicates with earlier batches):
//! - For WAMR `iwasm.exe` (7):
//!   - `kernel32.dll` / `kernelbase.dll` (`api-ms-win-core-path-l1-1-0.dll`): `PathCchCombine`
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-math-l1-1-0.dll`): `nanf`
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-runtime-l1-1-0.dll`): `feclearexcept`, `fetestexcept`
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-stdio-l1-1-0.dll`): `_mktemp_s`
//!   - `ucrtbase.dll` / `msvcrt.dll` (`api-ms-win-crt-time-l1-1-0.dll`): `_timespec64_get`
//!   - `ntdll.dll`: `NtQueryTimerResolution`
//! - For Bun `bun.exe` (10):
//!   - `kernel32.dll` / `kernelbase.dll`: `GetAppContainerNamedObjectPath`, `K32QueryWorkingSetEx`,
//!     `PrefetchVirtualMemory`
//!   - `ntdll.dll`: `NtCompareObjects`, `NtNotifyChangeDirectoryFile`, `NtOpenEvent`,
//!     `NtRemoveIoCompletionEx`, `NtSetIoCompletion`,
//!     `RtlDosPathNameToRelativeNtPathName_U_WithStatus`, `RtlReleaseRelativeName`

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::resolver::ImportResolution;
use crate::win64_os_ext::cli_batch10_ext::{
    hle_rtl_dos_path_name_to_nt_path_name_u_with_status, RtlRelativeNameU,
};
use crate::win64_os_ext::cli_batch8_ext::{hle_open_event_w, hle_path_cch_combine_ex};
use crate::win64_os_ext::uv_ext::UnicodeString;
use crate::win64_os_ext::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, NTSTATUS_INVALID_HANDLE,
    NTSTATUS_INVALID_PARAMETER, NTSTATUS_NOT_SUPPORTED, NTSTATUS_SUCCESS,
};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const NTDLL_DLL: &str = "ntdll.dll";

const STATUS_TIMEOUT: i32 = 0x0000_0102;
const STATUS_OBJECT_NAME_NOT_FOUND: i32 = 0xC000_0034u32 as i32;
const STATUS_NOT_SAME_OBJECT: i32 = 0xC000_01ACu32 as i32;

const TIME_UTC: i32 = 1;
const EINVAL: i32 = 22;

// Windows UCRT <fenv.h> floating-point exception bit masks.
pub const FE_INEXACT: i32 = 0x01;
pub const FE_UNDERFLOW: i32 = 0x02;
pub const FE_OVERFLOW: i32 = 0x04;
pub const FE_DIVBYZERO: i32 = 0x08;
pub const FE_INVALID: i32 = 0x10;
pub const FE_ALL_EXCEPT: i32 = FE_INEXACT | FE_UNDERFLOW | FE_OVERFLOW | FE_DIVBYZERO | FE_INVALID;

// Windows timer resolution values in 100-nanosecond intervals.
const TIMER_MAX_RES_100NS: u32 = 156_250; // 15.625 ms (coarsest)
const TIMER_MIN_RES_100NS: u32 = 5_000; // 0.5 ms (finest)
const TIMER_CUR_RES_100NS: u32 = 15_625; // 1.5625 ms

static MKTEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[cfg(not(target_arch = "x86_64"))]
std::thread_local! {
    static SW_FENV_FLAGS: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timespec64 {
    pub tv_sec: i64,
    pub tv_nsec: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PsapiWorkingSetExInformation {
    pub virtual_address: usize,
    pub virtual_attributes: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IoStatusBlock {
    pub status_or_pointer: usize,
    pub information: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ObjectAttributes {
    pub length: u32,
    pub root_directory: *mut c_void,
    pub object_name: *const UnicodeString,
    pub attributes: u32,
    pub security_descriptor: *mut c_void,
    pub security_quality_of_service: *mut c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileIoCompletionInformation {
    pub key_context: usize,
    pub apc_context: usize,
    pub io_status_status: i32,
    pub _pad: u32,
    pub io_status_information: usize,
}

#[derive(Debug, Clone, Copy)]
struct QueuedCompletion {
    key_context: usize,
    apc_context: usize,
    io_status: i32,
    io_status_information: usize,
}

fn iocp_queues() -> &'static Mutex<HashMap<usize, VecDeque<QueuedCompletion>>> {
    static QUEUES: OnceLock<Mutex<HashMap<usize, VecDeque<QueuedCompletion>>>> = OnceLock::new();
    QUEUES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x1000
}

fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x1000
}

fn set_last_error(code: u32) {
    // Reuse the shared last-error setter slot attached by the runtime if present.
    super::default_os_ext().cli_batch8_ext.set_last_error(code);
}

#[cfg(target_arch = "x86_64")]
fn read_mxcsr_fe_flags() -> i32 {
    let mut mxcsr: u32 = 0;
    // SAFETY: `stmxcsr` stores the current SSE MXCSR register into a stack `u32`.
    unsafe {
        std::arch::asm!("stmxcsr [{ptr}]", ptr = in(reg) &mut mxcsr, options(nostack, preserves_flags));
    }
    let mut flags = 0i32;
    if (mxcsr & 0x01) != 0 {
        flags |= FE_INVALID;
    }
    if (mxcsr & 0x04) != 0 {
        flags |= FE_DIVBYZERO;
    }
    if (mxcsr & 0x08) != 0 {
        flags |= FE_OVERFLOW;
    }
    if (mxcsr & 0x10) != 0 {
        flags |= FE_UNDERFLOW;
    }
    if (mxcsr & 0x20) != 0 {
        flags |= FE_INEXACT;
    }
    flags
}

#[cfg(target_arch = "x86_64")]
fn clear_mxcsr_fe_flags(excepts: i32) {
    let mut clear_mask: u32 = 0;
    if (excepts & FE_INVALID) != 0 {
        clear_mask |= 0x01;
    }
    if (excepts & FE_DIVBYZERO) != 0 {
        clear_mask |= 0x04;
    }
    if (excepts & FE_OVERFLOW) != 0 {
        clear_mask |= 0x08;
    }
    if (excepts & FE_UNDERFLOW) != 0 {
        clear_mask |= 0x10;
    }
    if (excepts & FE_INEXACT) != 0 {
        clear_mask |= 0x20;
    }
    if clear_mask == 0 {
        return;
    }
    let mut mxcsr: u32 = 0;
    // SAFETY: `stmxcsr`/`ldmxcsr` read and update only sticky SSE exception flags.
    unsafe {
        std::arch::asm!("stmxcsr [{ptr}]", ptr = in(reg) &mut mxcsr, options(nostack, preserves_flags));
        mxcsr &= !clear_mask;
        std::arch::asm!("ldmxcsr [{ptr}]", ptr = in(reg) &mxcsr, options(nostack, preserves_flags));
    }
}

fn fe_clear_impl(excepts: i32) -> i32 {
    let masked = excepts & FE_ALL_EXCEPT;
    #[cfg(target_arch = "x86_64")]
    clear_mxcsr_fe_flags(masked);
    #[cfg(not(target_arch = "x86_64"))]
    SW_FENV_FLAGS.with(|f| f.set(f.get() & !masked));
    0
}

fn fe_test_impl(excepts: i32) -> i32 {
    let masked = excepts & FE_ALL_EXCEPT;
    #[cfg(target_arch = "x86_64")]
    let current = read_mxcsr_fe_flags();
    #[cfg(not(target_arch = "x86_64"))]
    let current = SW_FENV_FLAGS.with(|f| f.get());
    current & masked
}

fn encode_base36_6(mut val: u64) -> [u8; 6] {
    const ALPHABET: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut out = [b'0'; 6];
    for slot in out.iter_mut().rev() {
        *slot = ALPHABET[(val % 36) as usize];
        val /= 36;
    }
    out
}

/// Parses an optional numeric payload from `tagp` and produces a quiet NaN `f32`.
fn build_quiet_nanf(tagp: *const u8) -> f32 {
    let mut payload = 0u32;
    if is_valid_guest_ptr(tagp) {
        let mut idx = 0usize;
        let mut bytes = [0u8; 32];
        while idx < bytes.len() {
            // SAFETY: Bounded read until NUL or 32 bytes.
            let b = unsafe { ptr::read(tagp.add(idx)) };
            if b == 0 {
                break;
            }
            bytes[idx] = b;
            idx += 1;
        }
        if let Ok(s) = std::str::from_utf8(&bytes[..idx]) {
            let trimmed = s.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                if let Ok(v) = u32::from_str_radix(hex, 16) {
                    payload = v & 0x003F_FFFF;
                }
            } else if let Ok(v) = trimmed.parse::<u32>() {
                payload = v & 0x003F_FFFF;
            }
        }
    }
    // IEEE-754 quiet NaN: exponent all 1s (0x7F80_0000), quiet bit set (0x0040_0000).
    f32::from_bits(0x7FC0_0000 | payload)
}

// ---- Win64 ABI Exports: WAMR (`iwasm.exe`) ----

win64_abi_fn!(hle_path_cch_combine(
    psz_path_out: *mut u16,
    cch_path_out: usize,
    psz_path_in: *const u16,
    psz_more: *const u16,
) -> i32 {
    unsafe { hle_path_cch_combine_ex(psz_path_out, cch_path_out, psz_path_in, psz_more, 0) }
});

win64_abi_fn!(hle_nanf(tagp: *const u8) -> f32 {
    build_quiet_nanf(tagp)
});

win64_abi_fn!(hle_feclearexcept(excepts: i32) -> i32 {
    fe_clear_impl(excepts)
});

win64_abi_fn!(hle_fetestexcept(excepts: i32) -> i32 {
    fe_test_impl(excepts)
});

win64_abi_fn!(hle_mktemp_s(name_template: *mut u8, size_in_chars: usize) -> i32 {
    if !is_valid_guest_mut_ptr(name_template) || size_in_chars < 7 {
        return EINVAL;
    }
    // Locate NUL terminator strictly within `size_in_chars`.
    let mut len = None;
    for i in 0..size_in_chars {
        // SAFETY: Caller guarantees `size_in_chars` bytes are valid at `name_template`.
        if unsafe { ptr::read(name_template.add(i)) } == 0 {
            len = Some(i);
            break;
        }
    }
    let Some(str_len) = len else {
        return EINVAL;
    };
    if str_len < 6 {
        return EINVAL;
    }
    let suffix_start = str_len - 6;
    for i in suffix_start..str_len {
        // SAFETY: `i < str_len < size_in_chars`.
        if unsafe { ptr::read(name_template.add(i)) } != b'X' {
            return EINVAL;
        }
    }
    let seq = MKTEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let seed = seq ^ (u64::from(std::process::id()) << 16);
    let replacement = encode_base36_6(seed);
    // SAFETY: All 6 bytes lie within `[0..str_len)` of `name_template`.
    unsafe {
        ptr::copy_nonoverlapping(
            replacement.as_ptr(),
            name_template.add(suffix_start),
            replacement.len(),
        );
    }
    0
});

win64_abi_fn!(hle_timespec64_get(ts: *mut Timespec64, base: i32) -> i32 {
    if !is_valid_guest_mut_ptr(ts) || base != TIME_UTC {
        return 0;
    }
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    // SAFETY: Validated writable `ts`.
    unsafe {
        ptr::write_unaligned(
            ts,
            Timespec64 {
                tv_sec: dur.as_secs() as i64,
                tv_nsec: dur.subsec_nanos() as i32,
            },
        );
    }
    base
});

win64_abi_fn!(hle_nt_query_timer_resolution(
    maximum_resolution: *mut u32,
    minimum_resolution: *mut u32,
    current_resolution: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(maximum_resolution)
        || !is_valid_guest_mut_ptr(minimum_resolution)
        || !is_valid_guest_mut_ptr(current_resolution)
    {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // SAFETY: All three output pointers validated above.
    unsafe {
        ptr::write_unaligned(maximum_resolution, TIMER_MAX_RES_100NS);
        ptr::write_unaligned(minimum_resolution, TIMER_MIN_RES_100NS);
        ptr::write_unaligned(current_resolution, TIMER_CUR_RES_100NS);
    }
    NTSTATUS_SUCCESS
});

// ---- Win64 ABI Exports: Bun (`bun.exe`) ----

win64_abi_fn!(hle_get_app_container_named_object_path(
    _token: *mut c_void,
    _app_container_sid: *mut c_void,
    object_path_length: u32,
    object_path: *mut u16,
    return_length: *mut u32,
) -> i32 {
    if !return_length.is_null() {
        if !is_valid_guest_mut_ptr(return_length) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // Outside an AppContainer the named object path is empty (1 wide char for NUL).
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(return_length, 1) };
    }
    if !object_path.is_null() {
        if !is_valid_guest_mut_ptr(object_path) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if object_path_length == 0 {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: Validated writable pointer and `object_path_length >= 1`.
        unsafe { ptr::write_unaligned(object_path, 0) };
    }
    set_last_error(0);
    1
});

win64_abi_fn!(hle_k32_query_working_set_ex(
    _h_process: *mut c_void,
    pv: *mut c_void,
    cb: u32,
) -> i32 {
    let entry_size = std::mem::size_of::<PsapiWorkingSetExInformation>();
    if !is_valid_guest_mut_ptr(pv) || (cb as usize) < entry_size {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let count = (cb as usize) / entry_size;
    let entries = pv.cast::<PsapiWorkingSetExInformation>();
    for i in 0..count {
        // SAFETY: Bounded by `cb / size_of::<PsapiWorkingSetExInformation>()`.
        let mut info = unsafe { ptr::read_unaligned(entries.add(i)) };
        // Mark non-null guest addresses as valid/resident (bit 0 = Valid).
        info.virtual_attributes = usize::from(info.virtual_address != 0);
        unsafe { ptr::write_unaligned(entries.add(i), info) };
    }
    set_last_error(0);
    1
});

win64_abi_fn!(hle_prefetch_virtual_memory(
    _h_process: *mut c_void,
    number_of_entries: usize,
    virtual_addresses: *const c_void,
    flags: u32,
) -> i32 {
    if flags != 0 || (number_of_entries > 0 && !is_valid_guest_ptr(virtual_addresses)) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(0);
    1
});

win64_abi_fn!(hle_nt_compare_objects(
    first_object_handle: *mut c_void,
    second_object_handle: *mut c_void,
) -> i32 {
    if first_object_handle.is_null() || second_object_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if first_object_handle == second_object_handle {
        NTSTATUS_SUCCESS
    } else {
        STATUS_NOT_SAME_OBJECT
    }
});

win64_abi_fn!(hle_nt_notify_change_directory_file(
    file_handle: *mut c_void,
    _event: *mut c_void,
    _apc_routine: *const c_void,
    _apc_context: *mut c_void,
    io_status_block: *mut IoStatusBlock,
    buffer: *mut c_void,
    length: u32,
    _completion_filter: u32,
    _watch_tree: u8,
) -> i32 {
    if file_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_guest_mut_ptr(io_status_block) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if length > 0 && !is_valid_guest_mut_ptr(buffer) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // SAFETY: `io_status_block` was validated writable above.
    unsafe {
        ptr::write_unaligned(
            io_status_block,
            IoStatusBlock {
                status_or_pointer: NTSTATUS_NOT_SUPPORTED as u32 as usize,
                information: 0,
            },
        );
    }
    NTSTATUS_NOT_SUPPORTED
});

win64_abi_fn!(hle_nt_open_event(
    event_handle: *mut *mut c_void,
    desired_access: u32,
    object_attributes: *const ObjectAttributes,
) -> i32 {
    if !is_valid_guest_mut_ptr(event_handle) || !is_valid_guest_ptr(object_attributes) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    // SAFETY: Validated writable output pointer.
    unsafe { ptr::write_unaligned(event_handle, ptr::null_mut()) };
    // SAFETY: Validated readable `object_attributes`.
    let oa = unsafe { ptr::read_unaligned(object_attributes) };
    if oa.object_name.is_null() || !is_valid_guest_ptr(oa.object_name) {
        return STATUS_OBJECT_NAME_NOT_FOUND;
    }
    // SAFETY: Validated readable `UnicodeString`.
    let us = unsafe { ptr::read_unaligned(oa.object_name) };
    if us.buffer.is_null() || us.length == 0 {
        return STATUS_OBJECT_NAME_NOT_FOUND;
    }
    let wchar_len = usize::from(us.length) / 2;
    if wchar_len == 0 || wchar_len > 1024 {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let mut name_w = Vec::with_capacity(wchar_len + 1);
    for i in 0..wchar_len {
        // SAFETY: Bounded copy from `us.buffer`.
        name_w.push(unsafe { ptr::read_unaligned(us.buffer.add(i)) });
    }
    name_w.push(0);
    let h = unsafe { hle_open_event_w(desired_access, 0, name_w.as_ptr()) };
    if h.is_null() {
        STATUS_OBJECT_NAME_NOT_FOUND
    } else {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(event_handle, h) };
        NTSTATUS_SUCCESS
    }
});

win64_abi_fn!(hle_nt_set_io_completion(
    io_completion_handle: *mut c_void,
    key_context: *mut c_void,
    apc_context: *mut c_void,
    io_status: i32,
    io_status_information: usize,
) -> i32 {
    if io_completion_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let mut map = iocp_queues()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.entry(io_completion_handle as usize)
        .or_default()
        .push_back(QueuedCompletion {
            key_context: key_context as usize,
            apc_context: apc_context as usize,
            io_status,
            io_status_information,
        });
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_nt_remove_io_completion_ex(
    io_completion_handle: *mut c_void,
    io_completion_information: *mut FileIoCompletionInformation,
    count: u32,
    num_entries_removed: *mut u32,
    timeout: *const i64,
    _alertable: u8,
) -> i32 {
    if io_completion_handle.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_guest_mut_ptr(num_entries_removed) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if count == 0 || !is_valid_guest_mut_ptr(io_completion_information) {
        // SAFETY: Validated writable output pointer.
        unsafe { ptr::write_unaligned(num_entries_removed, 0) };
        return NTSTATUS_INVALID_PARAMETER;
    }
    let drain = |handle: usize, out: *mut FileIoCompletionInformation, max_count: usize| -> u32 {
        let mut map = iocp_queues()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(q) = map.get_mut(&handle) else {
            return 0;
        };
        let mut removed = 0u32;
        while (removed as usize) < max_count {
            let Some(item) = q.pop_front() else {
                break;
            };
            // SAFETY: Caller guarantees `count` entries writable at `out`.
            unsafe {
                ptr::write_unaligned(
                    out.add(removed as usize),
                    FileIoCompletionInformation {
                        key_context: item.key_context,
                        apc_context: item.apc_context,
                        io_status_status: item.io_status,
                        _pad: 0,
                        io_status_information: item.io_status_information,
                    },
                );
            }
            removed += 1;
        }
        removed
    };

    let removed = drain(
        io_completion_handle as usize,
        io_completion_information,
        count as usize,
    );
    if removed > 0 {
        unsafe { ptr::write_unaligned(num_entries_removed, removed) };
        return NTSTATUS_SUCCESS;
    }

    // If a relative negative timeout was passed, yield briefly (capped at 50 ms)
    // and check once more so poll loops do not spin.
    if is_valid_guest_ptr(timeout) {
        // SAFETY: Validated readable pointer.
        let raw_100ns = unsafe { ptr::read_unaligned(timeout) };
        if raw_100ns < 0 {
            let wait_ns = raw_100ns.unsigned_abs().saturating_mul(100);
            let capped = Duration::from_nanos(wait_ns).min(Duration::from_millis(50));
            if !capped.is_zero() {
                std::thread::sleep(capped);
                let removed_after = drain(
                    io_completion_handle as usize,
                    io_completion_information,
                    count as usize,
                );
                if removed_after > 0 {
                    unsafe { ptr::write_unaligned(num_entries_removed, removed_after) };
                    return NTSTATUS_SUCCESS;
                }
            }
        }
    }

    unsafe { ptr::write_unaligned(num_entries_removed, 0) };
    STATUS_TIMEOUT
});

win64_abi_fn!(hle_rtl_dos_path_name_to_relative_nt_path_name_u_with_status(
    dos_file_name: *const u16,
    nt_file_name: *mut UnicodeString,
    file_part: *mut *mut u16,
    relative_name: *mut RtlRelativeNameU,
) -> i32 {
    unsafe {
        hle_rtl_dos_path_name_to_nt_path_name_u_with_status(
            dos_file_name,
            nt_file_name,
            file_part,
            relative_name,
        )
    }
});

win64_abi_fn!(hle_rtl_release_relative_name(relative_name: *mut RtlRelativeNameU) -> () {
    if !is_valid_guest_mut_ptr(relative_name) {
        return;
    }
    // SAFETY: Validated writable pointer. `RtlDosPathNameToNtPathName_U_WithStatus`
    // always leaves `cur_dir_ref` null, so clearing the struct releases cleanly.
    unsafe {
        ptr::write_unaligned(
            relative_name,
            RtlRelativeNameU {
                relative_name: UnicodeString {
                    length: 0,
                    maximum_length: 0,
                    buffer: ptr::null_mut(),
                },
                containing_directory: ptr::null_mut(),
                cur_dir_ref: ptr::null_mut(),
            },
        );
    }
});

// ---- Dispatch Registration ----

/// Classifies the 17 new Win64 OS exports added in batch 22.
pub fn classify_export(module_name: &str, sym_name: &str) -> Option<ImportResolution> {
    match (module_name, sym_name) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "PathCchCombine"
            | "GetAppContainerNamedObjectPath"
            | "K32QueryWorkingSetEx"
            | "PrefetchVirtualMemory",
        )
        | (
            UCRTBASE_DLL | MSVCRT_DLL,
            "nanf" | "feclearexcept" | "fetestexcept" | "_mktemp_s" | "_timespec64_get",
        )
        | (
            NTDLL_DLL,
            "NtQueryTimerResolution"
            | "NtCompareObjects"
            | "NtNotifyChangeDirectoryFile"
            | "NtOpenEvent"
            | "NtRemoveIoCompletionEx"
            | "NtSetIoCompletion"
            | "RtlDosPathNameToRelativeNtPathName_U_WithStatus"
            | "RtlReleaseRelativeName",
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves the 17 new Win64 OS exports added in batch 22 to their Win64 ABI fn pointers.
pub fn lookup_export(module_name: &str, sym_name: &str) -> Option<u64> {
    let addr = match (module_name, sym_name) {
        (KERNEL32_DLL | KERNELBASE_DLL, "PathCchCombine") => {
            hle_path_cch_combine as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetAppContainerNamedObjectPath") => {
            hle_get_app_container_named_object_path as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "K32QueryWorkingSetEx") => {
            hle_k32_query_working_set_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "PrefetchVirtualMemory") => {
            hle_prefetch_virtual_memory as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "nanf") => hle_nanf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "feclearexcept") => hle_feclearexcept as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "fetestexcept") => hle_fetestexcept as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_mktemp_s") => hle_mktemp_s as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_timespec64_get") => hle_timespec64_get as *const () as usize,
        (NTDLL_DLL, "NtQueryTimerResolution") => {
            hle_nt_query_timer_resolution as *const () as usize
        }
        (NTDLL_DLL, "NtCompareObjects") => hle_nt_compare_objects as *const () as usize,
        (NTDLL_DLL, "NtNotifyChangeDirectoryFile") => {
            hle_nt_notify_change_directory_file as *const () as usize
        }
        (NTDLL_DLL, "NtOpenEvent") => hle_nt_open_event as *const () as usize,
        (NTDLL_DLL, "NtRemoveIoCompletionEx") => {
            hle_nt_remove_io_completion_ex as *const () as usize
        }
        (NTDLL_DLL, "NtSetIoCompletion") => hle_nt_set_io_completion as *const () as usize,
        (NTDLL_DLL, "RtlDosPathNameToRelativeNtPathName_U_WithStatus") => {
            hle_rtl_dos_path_name_to_relative_nt_path_name_u_with_status as *const () as usize
        }
        (NTDLL_DLL, "RtlReleaseRelativeName") => {
            hle_rtl_release_relative_name as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::cli_batch10_ext::hle_rtl_free_unicode_string;

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn batch22_exports_all_registered() {
        let pairs = [
            ("kernel32.dll", "PathCchCombine"),
            ("kernelbase.dll", "PathCchCombine"),
            ("kernel32.dll", "GetAppContainerNamedObjectPath"),
            ("kernel32.dll", "K32QueryWorkingSetEx"),
            ("kernel32.dll", "PrefetchVirtualMemory"),
            ("ucrtbase.dll", "nanf"),
            ("ucrtbase.dll", "feclearexcept"),
            ("ucrtbase.dll", "fetestexcept"),
            ("ucrtbase.dll", "_mktemp_s"),
            ("ucrtbase.dll", "_timespec64_get"),
            ("ntdll.dll", "NtQueryTimerResolution"),
            ("ntdll.dll", "NtCompareObjects"),
            ("ntdll.dll", "NtNotifyChangeDirectoryFile"),
            ("ntdll.dll", "NtOpenEvent"),
            ("ntdll.dll", "NtRemoveIoCompletionEx"),
            ("ntdll.dll", "NtSetIoCompletion"),
            (
                "ntdll.dll",
                "RtlDosPathNameToRelativeNtPathName_U_WithStatus",
            ),
            ("ntdll.dll", "RtlReleaseRelativeName"),
        ];
        for (dll, sym) in pairs {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
            assert_eq!(
                crate::win64_os_ext::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing global classify for {dll}!{sym}"
            );
            assert!(
                crate::win64_os_ext::lookup_win64_os_export(dll, sym).is_some(),
                "missing global lookup for {dll}!{sym}"
            );
        }
        assert!(classify_export("ntdll.dll", "NoSuchExport").is_none());
        assert!(lookup_export("ntdll.dll", "NoSuchExport").is_none());
    }

    #[test]
    fn path_cch_combine_joins_and_rejects_short_buffer() {
        let a = to_wide_nul(r"D:\work");
        let b = to_wide_nul(r"sub\module.wasm");
        let mut out = [0u16; 64];
        assert_eq!(
            unsafe { hle_path_cch_combine(out.as_mut_ptr(), out.len(), a.as_ptr(), b.as_ptr()) },
            0
        );
        let nul = out.iter().position(|&c| c == 0).unwrap();
        let joined = String::from_utf16(&out[..nul]).unwrap();
        assert_eq!(joined, r"D:\work\sub\module.wasm");

        let mut tiny = [0xFFFFu16; 4];
        assert_ne!(
            unsafe { hle_path_cch_combine(tiny.as_mut_ptr(), tiny.len(), a.as_ptr(), b.as_ptr()) },
            0
        );
        assert_eq!(tiny[0], 0);
    }

    #[test]
    fn nanf_and_fenv_flags_round_trip() {
        let n1 = unsafe { hle_nanf(c"".as_ptr().cast()) };
        assert!(n1.is_nan());
        let n2 = unsafe { hle_nanf(c"0x1234".as_ptr().cast()) };
        assert!(n2.is_nan());
        assert_eq!(n2.to_bits() & 0x003F_FFFF, 0x1234);

        assert_eq!(unsafe { hle_feclearexcept(FE_ALL_EXCEPT) }, 0);
        assert_eq!(unsafe { hle_fetestexcept(FE_ALL_EXCEPT) }, 0);
    }

    #[test]
    fn mktemp_s_replaces_six_x_and_validates_inputs() {
        let mut buf1 = *b"tmp_XXXXXX\0";
        let mut buf2 = *b"tmp_XXXXXX\0";
        assert_eq!(unsafe { hle_mktemp_s(buf1.as_mut_ptr(), buf1.len()) }, 0);
        assert_eq!(unsafe { hle_mktemp_s(buf2.as_mut_ptr(), buf2.len()) }, 0);
        assert_ne!(buf1, buf2);
        assert_eq!(&buf1[..4], b"tmp_");
        assert_eq!(buf1[10], 0);
        assert!(buf1[4..10].iter().all(|b| b.is_ascii_alphanumeric()));

        // Invalid templates / short sizes must return EINVAL.
        let mut bad = *b"tmp_XXXXX\0";
        assert_eq!(unsafe { hle_mktemp_s(bad.as_mut_ptr(), bad.len()) }, EINVAL);
        assert_eq!(unsafe { hle_mktemp_s(ptr::null_mut(), 12) }, EINVAL);
        let mut too_short = *b"XXXXXX\0";
        assert_eq!(unsafe { hle_mktemp_s(too_short.as_mut_ptr(), 5) }, EINVAL);
    }

    #[test]
    fn timespec64_get_and_timer_resolution() {
        let mut ts = Timespec64 {
            tv_sec: 0,
            tv_nsec: -1,
        };
        assert_eq!(unsafe { hle_timespec64_get(&mut ts, TIME_UTC) }, TIME_UTC);
        assert!(ts.tv_sec > 1_600_000_000);
        assert!((0..1_000_000_000).contains(&ts.tv_nsec));
        assert_eq!(unsafe { hle_timespec64_get(&mut ts, 99) }, 0);
        assert_eq!(unsafe { hle_timespec64_get(ptr::null_mut(), TIME_UTC) }, 0);

        let (mut mx, mut mn, mut cur) = (0u32, 0u32, 0u32);
        assert_eq!(
            unsafe { hle_nt_query_timer_resolution(&mut mx, &mut mn, &mut cur) },
            NTSTATUS_SUCCESS
        );
        assert!(mx >= cur && cur >= mn && mn > 0);
        assert_eq!(
            unsafe { hle_nt_query_timer_resolution(ptr::null_mut(), &mut mn, &mut cur) },
            NTSTATUS_INVALID_PARAMETER
        );
    }

    #[test]
    fn app_container_working_set_and_prefetch() {
        let mut ret_len = 99u32;
        let mut path = [0xFFFFu16; 8];
        assert_eq!(
            unsafe {
                hle_get_app_container_named_object_path(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    path.len() as u32,
                    path.as_mut_ptr(),
                    &mut ret_len,
                )
            },
            1
        );
        assert_eq!(ret_len, 1);
        assert_eq!(path[0], 0);
        assert_eq!(
            unsafe {
                hle_get_app_container_named_object_path(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                    path.as_mut_ptr(),
                    &mut ret_len,
                )
            },
            0
        );

        let mut ws = [
            PsapiWorkingSetExInformation {
                virtual_address: 0x1000_0000,
                virtual_attributes: 0,
            },
            PsapiWorkingSetExInformation {
                virtual_address: 0,
                virtual_attributes: 0xFF,
            },
        ];
        assert_eq!(
            unsafe {
                hle_k32_query_working_set_ex(
                    ptr::null_mut(),
                    ws.as_mut_ptr().cast(),
                    std::mem::size_of_val(&ws) as u32,
                )
            },
            1
        );
        assert_eq!(ws[0].virtual_attributes, 1);
        assert_eq!(ws[1].virtual_attributes, 0);

        assert_eq!(
            unsafe { hle_prefetch_virtual_memory(ptr::null_mut(), 0, ptr::null(), 0) },
            1
        );
        assert_eq!(
            unsafe { hle_prefetch_virtual_memory(ptr::null_mut(), 1, ptr::null(), 0) },
            0
        );
    }

    #[test]
    fn nt_compare_notify_open_event_and_iocp_round_trip() {
        let h1 = 0x1234usize as *mut c_void;
        let h2 = 0x5678usize as *mut c_void;
        assert_eq!(unsafe { hle_nt_compare_objects(h1, h1) }, NTSTATUS_SUCCESS);
        assert_eq!(
            unsafe { hle_nt_compare_objects(h1, h2) },
            STATUS_NOT_SAME_OBJECT
        );
        assert_eq!(
            unsafe { hle_nt_compare_objects(ptr::null_mut(), h1) },
            NTSTATUS_INVALID_HANDLE
        );

        let mut iosb = IoStatusBlock {
            status_or_pointer: 0,
            information: 99,
        };
        assert_eq!(
            unsafe {
                hle_nt_notify_change_directory_file(
                    h1,
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null_mut(),
                    &mut iosb,
                    ptr::null_mut(),
                    0,
                    0,
                    0,
                )
            },
            NTSTATUS_NOT_SUPPORTED
        );
        assert_eq!(iosb.information, 0);

        let mut out_event = 0xDEADusize as *mut c_void;
        let ev_name = to_wide_nul(r"\BaseNamedObjects\al_missing_batch22_ev");
        let us = UnicodeString {
            length: ((ev_name.len() - 1) * 2) as u16,
            maximum_length: (ev_name.len() * 2) as u16,
            buffer: ev_name.as_ptr().cast_mut(),
        };
        let oa = ObjectAttributes {
            length: std::mem::size_of::<ObjectAttributes>() as u32,
            root_directory: ptr::null_mut(),
            object_name: &us,
            attributes: 0,
            security_descriptor: ptr::null_mut(),
            security_quality_of_service: ptr::null_mut(),
        };
        assert_eq!(
            unsafe { hle_nt_open_event(&mut out_event, 0, &oa) },
            STATUS_OBJECT_NAME_NOT_FOUND
        );
        assert!(out_event.is_null());

        // Round-trip IOCP queue using a unique sentinel handle.
        let iocp_h = 0xB220_0001usize as *mut c_void;
        assert_eq!(
            unsafe {
                hle_nt_set_io_completion(
                    iocp_h,
                    0xAAAAusize as *mut c_void,
                    0xBBBBusize as *mut c_void,
                    0,
                    42,
                )
            },
            NTSTATUS_SUCCESS
        );
        let mut entries = [FileIoCompletionInformation {
            key_context: 0,
            apc_context: 0,
            io_status_status: -1,
            _pad: 0,
            io_status_information: 0,
        }; 2];
        let mut removed = 0u32;
        assert_eq!(
            unsafe {
                hle_nt_remove_io_completion_ex(
                    iocp_h,
                    entries.as_mut_ptr(),
                    2,
                    &mut removed,
                    ptr::null(),
                    0,
                )
            },
            NTSTATUS_SUCCESS
        );
        assert_eq!(removed, 1);
        assert_eq!(entries[0].key_context, 0xAAAA);
        assert_eq!(entries[0].apc_context, 0xBBBB);
        assert_eq!(entries[0].io_status_information, 42);

        // Empty queue returns STATUS_TIMEOUT immediately with null timeout.
        assert_eq!(
            unsafe {
                hle_nt_remove_io_completion_ex(
                    iocp_h,
                    entries.as_mut_ptr(),
                    2,
                    &mut removed,
                    ptr::null(),
                    0,
                )
            },
            STATUS_TIMEOUT
        );
        assert_eq!(removed, 0);
    }

    #[test]
    fn rtl_relative_nt_path_and_release() {
        let dos = to_wide_nul(r"D:\work\test.js");
        let mut nt = UnicodeString {
            length: 0,
            maximum_length: 0,
            buffer: ptr::null_mut(),
        };
        let mut rel = RtlRelativeNameU {
            relative_name: UnicodeString {
                length: 12,
                maximum_length: 14,
                buffer: 0x1000usize as *mut u16,
            },
            containing_directory: 0x2000usize as *mut c_void,
            cur_dir_ref: 0x3000usize as *mut c_void,
        };
        let status = unsafe {
            hle_rtl_dos_path_name_to_relative_nt_path_name_u_with_status(
                dos.as_ptr(),
                &mut nt,
                ptr::null_mut(),
                &mut rel,
            )
        };
        assert_eq!(status, NTSTATUS_SUCCESS);
        assert!(!nt.buffer.is_null());
        unsafe { hle_rtl_free_unicode_string(&mut nt) };

        unsafe { hle_rtl_release_relative_name(&mut rel) };
        assert_eq!(rel.relative_name.length, 0);
        assert!(rel.relative_name.buffer.is_null());
        assert!(rel.containing_directory.is_null());
        assert!(rel.cur_dir_ref.is_null());
    }
}
