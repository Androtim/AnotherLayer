//! Win64 guest-thread context on Linux `x86_64`: the `gs`-based Thread Environment Block.
//!
//! Rust already provides the calling convention (`extern "win64"` works on Linux), so no
//! assembly thunks are needed to call into PE code or be called back by it. What Linux lacks
//! is the per-thread block that Windows x64 code reads through `gs:` (self pointer, stack
//! bounds, thread ids, static TLS array, last error). glibc keeps its own TLS in `fs`, so
//! `gs` is free to point at a guest TEB.
// Spec: https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winternl/ns-winternl-teb
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-nt_tib
// Spec: https://man7.org/linux/man-pages/man2/arch_prctl.2.html

use al_core::{AlError, ErrorKind};
use std::marker::PhantomData;

const SYS_ARCH_PRCTL: i64 = 158;
const SYS_GETTID: i64 = 186;
const ARCH_SET_GS: i64 = 0x1001;
const ARCH_GET_GS: i64 = 0x1004;

/// TEB field offsets (bytes) on Windows x64.
pub const TEB_STACK_BASE: usize = 0x08;
pub const TEB_STACK_LIMIT: usize = 0x10;
pub const TEB_SELF: usize = 0x30;
pub const TEB_PROCESS_ID: usize = 0x40;
pub const TEB_THREAD_ID: usize = 0x48;
pub const TEB_TLS_POINTER: usize = 0x58;
pub const TEB_LAST_ERROR: usize = 0x68;

const TEB_WORDS: usize = 0x2000 / 8;
/// Static TLS slots reachable through `gs:[0x58]`.
pub const GUEST_TLS_SLOTS: usize = 64;

#[link(name = "c")]
unsafe extern "C" {
    fn syscall(number: i64, ...) -> i64;
}

#[repr(C, align(16))]
struct TebPage([u64; TEB_WORDS]);

fn backend_error(message: impl Into<String>) -> AlError {
    AlError::new(ErrorKind::BackendFailure, "runtime::linux_abi", message)
}

fn read_gs_base() -> Result<u64, AlError> {
    let mut base = 0u64;
    // SAFETY: ARCH_GET_GS writes one u64 through the pointer, which outlives the call.
    let rc = unsafe { syscall(SYS_ARCH_PRCTL, ARCH_GET_GS, std::ptr::addr_of_mut!(base)) };
    if rc != 0 {
        return Err(backend_error("arch_prctl(ARCH_GET_GS) failed"));
    }
    Ok(base)
}

fn write_gs_base(base: u64) -> Result<(), AlError> {
    // SAFETY: only changes the calling thread's GS base; nothing in Rust or glibc on x86_64
    // Linux addresses memory through GS.
    let rc = unsafe { syscall(SYS_ARCH_PRCTL, ARCH_SET_GS, base) };
    if rc != 0 {
        return Err(backend_error("arch_prctl(ARCH_SET_GS) failed"));
    }
    Ok(())
}

/// Bounds `(limit, base)` of the mapping that holds the calling thread's stack.
fn current_stack_bounds() -> Result<(u64, u64), AlError> {
    let marker = 0u8;
    let here = std::ptr::addr_of!(marker) as u64;
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    maps.lines()
        .filter_map(|line| {
            let (low, high) = line.split_whitespace().next()?.split_once('-')?;
            Some((
                u64::from_str_radix(low, 16).ok()?,
                u64::from_str_radix(high, 16).ok()?,
            ))
        })
        .find(|&(low, high)| (low..high).contains(&here))
        .ok_or_else(|| backend_error("stack mapping not found in /proc/self/maps"))
}

/// A guest TEB installed as the calling thread's `gs` base. Dropping it restores the previous
/// base. Not `Send`: it belongs to the thread that installed it.
pub struct GuestTeb {
    teb: Box<TebPage>,
    tls: Box<[u64; GUEST_TLS_SLOTS]>,
    previous_gs: u64,
    _not_send: PhantomData<*const ()>,
}

impl GuestTeb {
    /// Builds a TEB for the calling thread and points `gs` at it.
    pub fn install() -> Result<Self, AlError> {
        let (stack_limit, stack_base) = current_stack_bounds()?;
        let previous_gs = read_gs_base()?;
        let mut teb = Box::new(TebPage([0; TEB_WORDS]));
        let tls = Box::new([0u64; GUEST_TLS_SLOTS]);
        let self_address = teb.0.as_ptr() as u64;
        // SAFETY: gettid takes no arguments and cannot fail.
        let thread_id = unsafe { syscall(SYS_GETTID) } as u64;
        for (offset, value) in [
            (TEB_STACK_BASE, stack_base),
            (TEB_STACK_LIMIT, stack_limit),
            (TEB_SELF, self_address),
            (TEB_PROCESS_ID, u64::from(std::process::id())),
            (TEB_THREAD_ID, thread_id),
            (TEB_TLS_POINTER, tls.as_ptr() as u64),
        ] {
            teb.0[offset / 8] = value;
        }
        write_gs_base(self_address)?;
        Ok(Self {
            teb,
            tls,
            previous_gs,
            _not_send: PhantomData,
        })
    }

    /// Guest-visible address of this TEB (also stored at `gs:[0x30]`).
    #[must_use]
    pub fn address(&self) -> u64 {
        self.teb.0.as_ptr() as u64
    }

    /// Guest-visible address of the static TLS slot array stored at `gs:[0x58]`.
    #[must_use]
    pub fn tls_array_address(&self) -> u64 {
        self.tls.as_ptr() as u64
    }
}

impl Drop for GuestTeb {
    fn drop(&mut self) {
        // A failure here would leave GS pointing at freed memory that host code never reads.
        let _ = write_gs_base(self.previous_gs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapper::ExecutableThunkArena;

    /// Maps `code` executable and returns the arena with the entry address.
    fn load(code: &[u8]) -> (ExecutableThunkArena, u64) {
        let mut arena = ExecutableThunkArena::new(code.len()).unwrap();
        let entry = arena.emit_stub(code).unwrap();
        arena.finalize_rx().unwrap();
        (arena, entry)
    }

    /// `mov rax, gs:[offset]; ret`
    fn read_teb(offset: usize) -> u64 {
        let mut code = vec![0x65, 0x48, 0x8B, 0x04, 0x25];
        code.extend_from_slice(&(offset as u32).to_le_bytes());
        code.push(0xC3);
        let (_arena, entry) = load(&code);
        // SAFETY: `entry` is a complete RX function that only reads the installed TEB.
        let f: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(entry as usize) };
        f()
    }

    #[test]
    fn guest_code_reads_the_teb_through_gs_and_drop_restores_it() {
        let before = read_gs_base().unwrap();
        {
            let teb = GuestTeb::install().unwrap();
            assert_eq!(read_teb(TEB_SELF), teb.address());
            assert_eq!(read_teb(TEB_TLS_POINTER), teb.tls_array_address());
            assert_eq!(read_teb(TEB_PROCESS_ID), u64::from(std::process::id()));
            assert_eq!(read_teb(TEB_LAST_ERROR), 0);
            let local = 0u8;
            let here = std::ptr::addr_of!(local) as u64;
            assert!((read_teb(TEB_STACK_LIMIT)..read_teb(TEB_STACK_BASE)).contains(&here));
        }
        assert_eq!(read_gs_base().unwrap(), before);
    }

    #[test]
    fn each_thread_gets_its_own_teb() {
        let main = GuestTeb::install().unwrap();
        let main_id = read_teb(TEB_THREAD_ID);
        let (other_self, other_id) = std::thread::spawn(|| {
            let _teb = GuestTeb::install().unwrap();
            (read_teb(TEB_SELF), read_teb(TEB_THREAD_ID))
        })
        .join()
        .unwrap();
        assert_ne!(other_self, main.address());
        assert_ne!(other_id, main_id);
        assert_eq!(
            read_teb(TEB_SELF),
            main.address(),
            "unaffected by the other thread"
        );
    }

    extern "win64" fn host_callback(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
        // Allocation and formatting exercise stack alignment and glibc TLS from a guest call.
        let text = format!("{:.1}", a as f64);
        std::hint::black_box(text);
        a + 10 * b + 100 * c + 1000 * d + 10_000 * e + 100_000 * f
    }

    #[test]
    fn guest_calls_host_with_stack_arguments_and_keeps_nonvolatile_registers() {
        // push rsi; push rdi; sub rsp, 0x38; mov rax, rcx
        // mov rsi, 0x1111; mov rdi, 0x2222
        // [rsp+0x20] = 5; [rsp+0x28] = 6; ecx = 1; edx = 2; r8d = 3; r9d = 4; call rax
        // if rsi != 0x1111 || rdi != 0x2222 { rax = 0 }
        // add rsp, 0x38; pop rdi; pop rsi; ret
        let code: [u8; 96] = [
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x89, 0xC8, 0x48, 0xC7, 0xC6, 0x11, 0x11,
            0x00, 0x00, 0x48, 0xC7, 0xC7, 0x22, 0x22, 0x00, 0x00, 0x48, 0xC7, 0x44, 0x24, 0x20,
            0x05, 0x00, 0x00, 0x00, 0x48, 0xC7, 0x44, 0x24, 0x28, 0x06, 0x00, 0x00, 0x00, 0xB9,
            0x01, 0x00, 0x00, 0x00, 0xBA, 0x02, 0x00, 0x00, 0x00, 0x41, 0xB8, 0x03, 0x00, 0x00,
            0x00, 0x41, 0xB9, 0x04, 0x00, 0x00, 0x00, 0xFF, 0xD0, 0x48, 0x81, 0xFE, 0x11, 0x11,
            0x00, 0x00, 0x75, 0x09, 0x48, 0x81, 0xFF, 0x22, 0x22, 0x00, 0x00, 0x74, 0x02, 0x31,
            0xC0, 0x48, 0x83, 0xC4, 0x38, 0x5F, 0x5E, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC,
        ];
        let _teb = GuestTeb::install().unwrap();
        let (_arena, entry) = load(&code);
        type HostFn = extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64;
        // SAFETY: `entry` is a complete RX function following the Win64 ABI.
        let guest: extern "win64" fn(HostFn) -> u64 =
            unsafe { std::mem::transmute(entry as usize) };
        assert_eq!(guest(host_callback), 654_321);
    }
}
