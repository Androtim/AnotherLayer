//! Win64 guest-thread context on Linux `x86_64`: the `gs`-based Thread Environment Block,
//! minimal 64-bit PEB (`gs:[0x60]`), static TLS blocks (`gs:[0x58]`), `mmap`/`mprotect` W^X
//! helpers, `SIGSEGV`/`SIGBUS` `PAGE_GUARD` + VEH bridge, and clean Win64 exit-jump trampolines.
//!
//! Rust already provides the calling convention (`extern "win64"` works on Linux), so no
//! assembly thunks are needed to call into PE code or be called back by it. What Linux lacks
//! is the per-thread block that Windows x64 code reads through `gs:` (self pointer, stack
//! bounds, thread ids, static TLS array, PEB, last error). glibc keeps its own TLS in `fs`, so
//! `gs` is free to point at a guest TEB.
// Spec: https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winternl/ns-winternl-teb
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winternl/ns-winternl-peb
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winternl/ns-winternl-rtl_user_process_parameters
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-nt_tib
// Spec: https://man7.org/linux/man-pages/man2/arch_prctl.2.html

use al_core::{AlError, ErrorKind};
use al_loader::StaticTlsPlan;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::Cell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use std::sync::{Arc, Mutex, OnceLock};

const SYS_ARCH_PRCTL: i64 = 158;
const SYS_GETTID: i64 = 186;
const SYS_MEMFD_CREATE: i64 = 319;
const MFD_CLOEXEC: u32 = 0x0001;
const ARCH_SET_GS: i64 = 0x1001;
const ARCH_GET_GS: i64 = 0x1004;

const PAGE_SIZE: usize = 4096;

const PROT_NONE: i32 = 0x0;
const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x2;
const PROT_EXEC: i32 = 0x4;
const MAP_SHARED: i32 = 0x01;
const MAP_PRIVATE: i32 = 0x02;
const MAP_FIXED: i32 = 0x10;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_FIXED_NOREPLACE: i32 = 0x10_0000;
const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;

const SIGILL: i32 = 4;
const SIGBUS: i32 = 7;
const SIGSEGV: i32 = 11;
const SA_SIGINFO: i32 = 0x4;
const SA_NODEFER: i32 = 0x4000_0000;

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
const EXCEPTION_GUARD_PAGE: u32 = 0x8000_0001;

const REG_R8: usize = 0;
const REG_R9: usize = 1;
const REG_R10: usize = 2;
const REG_R11: usize = 3;
const REG_R12: usize = 4;
const REG_R13: usize = 5;
const REG_R14: usize = 6;
const REG_R15: usize = 7;
const REG_RDI: usize = 8;
const REG_RSI: usize = 9;
const REG_RBP: usize = 10;
const REG_RBX: usize = 11;
const REG_RDX: usize = 12;
const REG_RAX: usize = 13;
const REG_RCX: usize = 14;
const REG_RSP: usize = 15;
const REG_RIP: usize = 16;
const REG_EFL: usize = 17;
const REG_ERR: usize = 19;

/// TEB field offsets (bytes) on Windows x64.
pub const TEB_STACK_BASE: usize = 0x08;
pub const TEB_STACK_LIMIT: usize = 0x10;
pub const TEB_FIBER_DATA: usize = 0x20;
pub const TEB_SELF: usize = 0x30;
pub const TEB_PROCESS_ID: usize = 0x40;
pub const TEB_THREAD_ID: usize = 0x48;
pub const TEB_TLS_POINTER: usize = 0x58;
pub const TEB_PEB_POINTER: usize = 0x60;
pub const TEB_LAST_ERROR: usize = 0x68;
// Spec: Windows x64 TEB (`winternl.h` / `ntddk.h`): `TlsSlots[64]` begins at `gs:[0x1480]`.
pub const TEB_TLS_SLOTS: usize = 0x1480;
pub const TEB_TLS_SLOT_COUNT: usize = 64;

/// PEB and `RTL_USER_PROCESS_PARAMETERS` offsets (bytes) on Windows x64.
pub const PEB_IMAGE_BASE_ADDRESS: usize = 0x10;
pub const PEB_PROCESS_PARAMETERS: usize = 0x20;
pub const PEB_PROCESS_HEAP: usize = 0x30;
pub const PROC_PARAMS_IMAGE_PATH_NAME: usize = 0x60;
pub const PROC_PARAMS_COMMAND_LINE: usize = 0x70;

const TEB_WORDS: usize = 0x2000 / 8;
/// Static TLS slots reachable through `gs:[0x58]`.
pub const GUEST_TLS_SLOTS: usize = 64;

#[link(name = "c")]
unsafe extern "C" {
    fn syscall(number: i64, ...) -> i64;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn sigaction(signum: i32, act: *const SigAction, oldact: *mut SigAction) -> i32;
}

std::arch::global_asm!(
    ".pushsection .text,\"ax\",@progbits",
    ".globl al_guest_call_trampoline",
    ".type al_guest_call_trampoline, @function",
    "al_guest_call_trampoline:",
    "push rbp",
    "mov rbp, rsp",
    "sub rsp, 32",
    "mov [rdi + 0x00], rbx",
    "mov [rdi + 0x08], rbp",
    "mov [rdi + 0x10], r12",
    "mov [rdi + 0x18], r13",
    "mov [rdi + 0x20], r14",
    "mov [rdi + 0x28], r15",
    "mov [rdi + 0x30], rsp",
    "lea rax, [rip + .Lal_guest_longjmp_land]",
    "mov [rdi + 0x38], rax",
    "stmxcsr [rdi + 0x40]",
    "mov rax, rsi",
    "mov rcx, rdx",
    "cld",
    "call rax",
    "mov eax, eax",
    "jmp .Lal_guest_call_done",
    ".Lal_guest_longjmp_land:",
    "mov eax, eax",
    "mov rdx, 1",
    "shl rdx, 32",
    "or rax, rdx",
    ".Lal_guest_call_done:",
    "mov rsp, rbp",
    "pop rbp",
    "ret",
    ".size al_guest_call_trampoline, .-al_guest_call_trampoline",
    "",
    ".globl al_guest_longjmp",
    ".type al_guest_longjmp, @function",
    "al_guest_longjmp:",
    // Spec: SysV AMD64 & Win64 ABI require DF=0 on function entry/return; restore saved MXCSR.
    "cld",
    "ldmxcsr [rdi + 0x40]",
    "mov rbx, [rdi + 0x00]",
    "mov rbp, [rdi + 0x08]",
    "mov r12, [rdi + 0x10]",
    "mov r13, [rdi + 0x18]",
    "mov r14, [rdi + 0x20]",
    "mov r15, [rdi + 0x28]",
    "mov rsp, [rdi + 0x30]",
    "mov eax, esi",
    "jmp qword ptr [rdi + 0x38]",
    ".size al_guest_longjmp, .-al_guest_longjmp",
    "",
    ".globl al_guest_chkstk",
    ".type al_guest_chkstk, @function",
    "al_guest_chkstk:",
    "push r10",
    "push r11",
    "pushfq",
    "lea r10, [rsp + 32]",
    "mov r11, rax",
    "cmp r11, 4096",
    "jb 2f",
    "1:",
    "sub r10, 4096",
    "test byte ptr [r10], 0",
    "sub r11, 4096",
    "cmp r11, 4096",
    "jae 1b",
    "2:",
    "sub r10, r11",
    "test byte ptr [r10], 0",
    "popfq",
    "pop r11",
    "pop r10",
    "ret",
    ".size al_guest_chkstk, .-al_guest_chkstk",
    ".popsection",
);

unsafe extern "C" {
    fn al_guest_call_trampoline(buf: *mut GuestExitJumpBuf, func_addr: u64, arg: u64) -> u64;
    fn al_guest_longjmp(buf: *const GuestExitJumpBuf, code: u32) -> !;
    fn al_guest_chkstk();
}

/// Host address of the Win64 `__chkstk` stack-probe intrinsic on Linux `x86_64`.
#[must_use]
pub fn chkstk_stub_addr() -> u64 {
    al_guest_chkstk as *const () as usize as u64
}

#[repr(C, align(16))]
struct TebPage([u64; TEB_WORDS]);

/// Windows x64 `UNICODE_STRING` descriptor (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct UnicodeString64 {
    pub length: u16,
    pub maximum_length: u16,
    pub _pad: u32,
    pub buffer: u64,
}

/// Minimal Windows x64 `RTL_USER_PROCESS_PARAMETERS` exposing `ImagePathName` (`+0x60`) and
/// `CommandLine` (`+0x70`).
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy)]
pub struct RtlUserProcessParameters64 {
    pub maximum_length: u32,
    pub length: u32,
    pub flags: u32,
    pub debug_flags: u32,
    pub reserved2: [u64; 10],
    pub image_path_name: UnicodeString64,
    pub command_line: UnicodeString64,
}

/// Minimal Windows x64 `PEB` (`gs:[0x60]`) exposing `ImageBaseAddress` (`+0x10`),
/// `ProcessParameters` (`+0x20`), and `ProcessHeap` (`+0x30`).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct Peb64 {
    pub inherited_address_space: u8,
    pub read_image_file_exec_options: u8,
    pub being_debugged: u8,
    pub bit_field: u8,
    pub _pad0: u32,
    pub mutant: u64,
    pub image_base_address: u64,
    pub ldr: u64,
    pub process_parameters: u64,
    pub sub_system_data: u64,
    pub process_heap: u64,
    pub _reserved_mid: [u64; 16],
    pub number_of_processors: u32,
    pub _reserved_os: [u32; 23],
    pub os_major_version: u32,
    pub os_minor_version: u32,
    pub os_build_number: u32,
    pub os_platform_id: u32,
    pub _pad_tail: u64,
}

/// Pinned 64-bit guest PEB + `RTL_USER_PROCESS_PARAMETERS` + UTF-16 backing buffers shared across
/// all threads of a guest execution.
pub struct GuestPeb {
    peb: Box<Peb64>,
    params: Box<RtlUserProcessParameters64>,
    _image_path_w: Box<[u16]>,
    _command_line_w: Box<[u16]>,
}

// Immutable after construction; pointers inside `peb` and `params` remain pinned on the heap.
unsafe impl Send for GuestPeb {}
unsafe impl Sync for GuestPeb {}

impl GuestPeb {
    /// Builds a pinned 64-bit PEB with UTF-16 `ImagePathName` and `CommandLine` strings.
    #[must_use]
    pub fn new(
        image_base: u64,
        image_path: &str,
        command_line: &str,
        process_heap: u64,
    ) -> Arc<Self> {
        const MAX_UNICODE_STRING_CHARS: usize = (u16::MAX as usize / 2) - 1;
        let mut image_w: Vec<u16> = image_path
            .encode_utf16()
            .take(MAX_UNICODE_STRING_CHARS)
            .collect();
        image_w.push(0);
        let image_path_w = image_w.into_boxed_slice();
        let image_bytes = ((image_path_w.len() - 1) * 2) as u16;
        let image_max_bytes = (image_path_w.len() * 2) as u16;

        let mut cmd_w: Vec<u16> = command_line
            .encode_utf16()
            .take(MAX_UNICODE_STRING_CHARS)
            .collect();
        cmd_w.push(0);
        let command_line_w = cmd_w.into_boxed_slice();
        let cmd_bytes = ((command_line_w.len() - 1) * 2) as u16;
        let cmd_max_bytes = (command_line_w.len() * 2) as u16;

        let params = Box::new(RtlUserProcessParameters64 {
            maximum_length: std::mem::size_of::<RtlUserProcessParameters64>() as u32,
            length: std::mem::size_of::<RtlUserProcessParameters64>() as u32,
            flags: 1, // RTL_USER_PROCESS_PARAMETERS_NORMALIZED
            debug_flags: 0,
            reserved2: [0; 10],
            image_path_name: UnicodeString64 {
                length: image_bytes,
                maximum_length: image_max_bytes,
                _pad: 0,
                buffer: image_path_w.as_ptr() as usize as u64,
            },
            command_line: UnicodeString64 {
                length: cmd_bytes,
                maximum_length: cmd_max_bytes,
                _pad: 0,
                buffer: command_line_w.as_ptr() as usize as u64,
            },
        });
        let params_addr = (&raw const *params) as usize as u64;
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1);

        let peb = Box::new(Peb64 {
            inherited_address_space: 0,
            read_image_file_exec_options: 0,
            being_debugged: 0,
            bit_field: 0,
            _pad0: 0,
            mutant: u64::MAX,
            image_base_address: image_base,
            ldr: 0,
            process_parameters: params_addr,
            sub_system_data: 0,
            process_heap,
            _reserved_mid: [0; 16],
            number_of_processors: cpus,
            _reserved_os: [0; 23],
            os_major_version: 10,
            os_minor_version: 0,
            os_build_number: 19045,
            os_platform_id: 2,
            _pad_tail: 0,
        });

        Arc::new(Self {
            peb,
            params,
            _image_path_w: image_path_w,
            _command_line_w: command_line_w,
        })
    }

    /// Guest-visible address of the `PEB` (`gs:[0x60]`).
    #[must_use]
    pub fn address(&self) -> u64 {
        (&raw const *self.peb) as usize as u64
    }

    /// Image base stored at `PEB+0x10`.
    #[must_use]
    pub const fn image_base(&self) -> u64 {
        self.peb.image_base_address
    }

    /// Address of `RTL_USER_PROCESS_PARAMETERS` stored at `PEB+0x20`.
    #[must_use]
    pub fn process_parameters_address(&self) -> u64 {
        (&raw const *self.params) as usize as u64
    }
}

/// Static TLS template attached to each guest thread's `TEB.ThreadLocalStoragePointer` (`gs:[0x58]`).
#[derive(Debug, Clone)]
pub struct GuestStaticTlsTemplate {
    pub tls_index: u32,
    pub template_data: Vec<u8>,
    pub zero_fill_bytes: u32,
    pub alignment: usize,
}

impl GuestStaticTlsTemplate {
    /// Builds a per-thread TLS template from a parsed PE64 [`StaticTlsPlan`].
    #[must_use]
    pub fn from_plan(plan: &StaticTlsPlan, tls_index: u32) -> Self {
        let enc = (plan.directory.characteristics >> 20) & 0xF;
        let alignment = if enc == 0 {
            64
        } else {
            (1usize << (enc - 1)).clamp(16, PAGE_SIZE)
        };
        Self {
            tls_index,
            template_data: plan.template_data.clone(),
            zero_fill_bytes: plan.zero_fill_bytes,
            alignment,
        }
    }
}

struct AlignedTlsBlock {
    ptr: NonNull<u8>,
    layout: Layout,
}

const MAX_STATIC_TLS_BYTES: usize = 64 * 1024 * 1024;

impl AlignedTlsBlock {
    fn allocate(tmpl: &GuestStaticTlsTemplate) -> Result<Self, AlError> {
        let total = tmpl
            .template_data
            .len()
            .checked_add(tmpl.zero_fill_bytes as usize)
            .ok_or_else(|| backend_error("static TLS block size overflow"))?;
        if total > MAX_STATIC_TLS_BYTES {
            return Err(backend_error(format!(
                "static TLS block size {total} exceeds safety cap ({MAX_STATIC_TLS_BYTES} bytes)"
            )));
        }
        let alloc_size = total.max(64);
        let align = tmpl.alignment.clamp(64, PAGE_SIZE).next_power_of_two();
        let layout = Layout::from_size_align(alloc_size, align)
            .map_err(|_| backend_error("invalid static TLS layout"))?;
        // SAFETY: `alloc_size >= 64` and `align` is a valid power-of-two alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| backend_error("static TLS allocation failed"))?;
        if !tmpl.template_data.is_empty() {
            // SAFETY: `ptr` is freshly allocated with at least `tmpl.template_data.len()` bytes.
            unsafe {
                ptr::copy_nonoverlapping(
                    tmpl.template_data.as_ptr(),
                    ptr.as_ptr(),
                    tmpl.template_data.len(),
                );
            }
        }
        Ok(Self { ptr, layout })
    }

    fn addr(&self) -> u64 {
        self.ptr.as_ptr() as usize as u64
    }
}

impl Drop for AlignedTlsBlock {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` via `alloc_zeroed`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

thread_local! {
    static CURRENT_GUEST_TEB_ADDR: Cell<u64> = const { Cell::new(0) };
    static FALLBACK_LAST_ERROR: Cell<u32> = const { Cell::new(0) };
}

fn backend_error(message: impl Into<String>) -> AlError {
    AlError::new(ErrorKind::BackendFailure, "runtime::linux_abi", message)
}

fn read_gs_base() -> Result<u64, AlError> {
    let mut base = 0u64;
    // SAFETY: ARCH_GET_GS writes one u64 through the pointer, which outlives the call.
    let rc = unsafe { syscall(SYS_ARCH_PRCTL, ARCH_GET_GS, ptr::addr_of_mut!(base)) };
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
    let here = ptr::addr_of!(marker) as u64;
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
    _tls_block: Option<AlignedTlsBlock>,
    _peb: Option<Arc<GuestPeb>>,
    previous_gs: u64,
    previous_teb_tl: u64,
    _not_send: PhantomData<*const ()>,
}

impl GuestTeb {
    /// Builds a minimal TEB for the calling thread and points `gs` at it.
    pub fn install() -> Result<Self, AlError> {
        Self::install_with_context(None, None)
    }

    /// Builds a TEB wired with an optional shared [`GuestPeb`] (`gs:[0x60]`) and per-thread
    /// static TLS block (`gs:[0x58]`) and points `gs` at it.
    pub fn install_with_context(
        peb: Option<Arc<GuestPeb>>,
        tls_template: Option<&GuestStaticTlsTemplate>,
    ) -> Result<Self, AlError> {
        let (stack_limit, stack_base) = current_stack_bounds()?;
        let previous_gs = read_gs_base()?;
        let mut teb = Box::new(TebPage([0; TEB_WORDS]));
        let mut tls = Box::new([0u64; GUEST_TLS_SLOTS]);
        let tls_block = if let Some(tmpl) = tls_template {
            let idx = tmpl.tls_index as usize;
            if idx >= GUEST_TLS_SLOTS {
                return Err(backend_error(format!(
                    "static TLS index {idx} exceeds GUEST_TLS_SLOTS ({GUEST_TLS_SLOTS})"
                )));
            }
            let block = AlignedTlsBlock::allocate(tmpl)?;
            tls[idx] = block.addr();
            Some(block)
        } else {
            None
        };

        let self_address = teb.0.as_ptr() as u64;
        // SAFETY: gettid takes no arguments and cannot fail.
        let thread_id = unsafe { syscall(SYS_GETTID) } as u64;
        let peb_address = peb.as_ref().map_or(0, |p| p.address());
        for (offset, value) in [
            (TEB_STACK_BASE, stack_base),
            (TEB_STACK_LIMIT, stack_limit),
            (TEB_SELF, self_address),
            (TEB_PROCESS_ID, u64::from(std::process::id())),
            (TEB_THREAD_ID, thread_id),
            (TEB_TLS_POINTER, tls.as_ptr() as u64),
            (TEB_PEB_POINTER, peb_address),
        ] {
            teb.0[offset / 8] = value;
        }
        write_gs_base(self_address)?;
        let previous_teb_tl = CURRENT_GUEST_TEB_ADDR.with(|c| {
            let prev = c.get();
            c.set(self_address);
            prev
        });
        Ok(Self {
            teb,
            tls,
            _tls_block: tls_block,
            _peb: peb,
            previous_gs,
            previous_teb_tl,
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

    /// Guest-visible address of the `PEB` stored at `gs:[0x60]` (`0` if unset).
    #[must_use]
    pub fn peb_address(&self) -> u64 {
        self.teb.0[TEB_PEB_POINTER / 8]
    }

    /// Returns the host address stored in static TLS slot `index` (`0` if unallocated).
    #[must_use]
    pub fn tls_slot_address(&self, index: usize) -> u64 {
        self.tls.get(index).copied().unwrap_or(0)
    }

    /// Reads the calling thread's Win32 `LastErrorValue` (`gs:[0x68]`).
    #[must_use]
    pub fn current_last_error() -> u32 {
        let teb_addr = CURRENT_GUEST_TEB_ADDR.with(Cell::get);
        if teb_addr != 0 {
            // SAFETY: `CURRENT_GUEST_TEB_ADDR` points to an active `TebPage` on this thread.
            unsafe { *((teb_addr as usize + TEB_LAST_ERROR) as *const u32) }
        } else {
            FALLBACK_LAST_ERROR.with(Cell::get)
        }
    }

    /// Updates the calling thread's Win32 `LastErrorValue` (`gs:[0x68]`).
    pub fn set_current_last_error(code: u32) {
        let teb_addr = CURRENT_GUEST_TEB_ADDR.with(Cell::get);
        if teb_addr != 0 {
            // SAFETY: `CURRENT_GUEST_TEB_ADDR` points to an active mutable `TebPage` on this thread.
            unsafe {
                *((teb_addr as usize + TEB_LAST_ERROR) as *mut u32) = code;
            }
        } else {
            FALLBACK_LAST_ERROR.with(|c| c.set(code));
        }
    }

    /// Updates the calling thread's `TEB.FiberData` (`gs:[0x20]`).
    pub fn set_current_fiber_data(fiber_data: u64) {
        let teb_addr = CURRENT_GUEST_TEB_ADDR.with(Cell::get);
        if teb_addr != 0 {
            // SAFETY: `CURRENT_GUEST_TEB_ADDR` points to an active `TebPage` on this thread.
            unsafe {
                *((teb_addr as usize + TEB_FIBER_DATA) as *mut u64) = fiber_data;
            }
        }
    }

    /// Mirrors a dynamic Win32 TLS slot (`TlsSetValue`, indices `0..64`) into `TEB.TlsSlots`
    /// (`gs:[0x1480 + slot * 8]`) for guests that read inline `gs:[0x1480]` directly.
    pub fn set_current_tls_slot(slot: u32, value: u64) {
        if (slot as usize) < TEB_TLS_SLOT_COUNT {
            let teb_addr = CURRENT_GUEST_TEB_ADDR.with(Cell::get);
            if teb_addr != 0 {
                // SAFETY: `CURRENT_GUEST_TEB_ADDR` points to an active `0x2000`-byte `TebPage`
                // on this thread, and `TEB_TLS_SLOTS + 63 * 8 < 0x2000`.
                unsafe {
                    *((teb_addr as usize + TEB_TLS_SLOTS + (slot as usize) * 8) as *mut u64) =
                        value;
                }
            }
        }
    }

    /// Returns the calling thread's Win32 thread ID (`gs:[0x48]`), or `gettid()` outside a TEB.
    #[must_use]
    pub fn current_thread_id() -> u32 {
        let teb_addr = CURRENT_GUEST_TEB_ADDR.with(Cell::get);
        if teb_addr != 0 {
            // SAFETY: `CURRENT_GUEST_TEB_ADDR` points to an active `TebPage` on this thread.
            unsafe { (*((teb_addr as usize + TEB_THREAD_ID) as *const u64)) as u32 }
        } else {
            // SAFETY: `gettid` takes no arguments and cannot fail.
            unsafe { syscall(SYS_GETTID) as u32 }
        }
    }
}

impl Drop for GuestTeb {
    fn drop(&mut self) {
        CURRENT_GUEST_TEB_ADDR.with(|c| c.set(self.previous_teb_tl));
        // A failure here would leave GS pointing at freed memory that host code never reads.
        let _ = write_gs_base(self.previous_gs);
    }
}

// ---- `mmap` / `mprotect` / `munmap` W^X Virtual Memory Helpers ----

/// Strict `W^X` protection flags for Linux guest virtual memory (never `RWX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LinuxVmProt {
    NoAccess = 0,
    ReadOnly = 1,
    ReadWrite = 2,
    ExecuteRead = 3,
}

impl LinuxVmProt {
    #[must_use]
    pub const fn to_posix(self) -> i32 {
        match self {
            Self::NoAccess => PROT_NONE,
            Self::ReadOnly => PROT_READ,
            Self::ReadWrite => PROT_READ | PROT_WRITE,
            Self::ExecuteRead => PROT_READ | PROT_EXEC,
        }
    }

    #[must_use]
    pub const fn to_win32(self) -> u32 {
        match self {
            Self::NoAccess => 0x01,    // PAGE_NOACCESS
            Self::ReadOnly => 0x02,    // PAGE_READONLY
            Self::ReadWrite => 0x04,   // PAGE_READWRITE
            Self::ExecuteRead => 0x20, // PAGE_EXECUTE_READ
        }
    }

    /// Maps Win32 `PAGE_*` protection flags to strict `W^X` [`LinuxVmProt`], clamping `RWX`
    /// requests to `ReadWrite` and reporting whether `PAGE_GUARD` (`0x100`) was requested.
    #[must_use]
    pub const fn from_win32_wx(protect: u32) -> (Self, bool) {
        const PAGE_GUARD: u32 = 0x100;
        let has_guard = (protect & PAGE_GUARD) != 0;
        let base = protect & 0xFF;
        let prot = match base {
            0x01 => Self::NoAccess,
            0x02 => Self::ReadOnly,
            0x04 | 0x08 | 0x40 | 0x80 => Self::ReadWrite,
            0x10 | 0x20 => Self::ExecuteRead,
            _ => Self::ReadWrite,
        };
        (prot, has_guard)
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ReadOnly,
            2 => Self::ReadWrite,
            3 => Self::ExecuteRead,
            _ => Self::NoAccess,
        }
    }
}

/// RAII Linux `mmap` / `mprotect` / `munmap` virtual memory mapping enforcing strict `W^X`.
pub struct LinuxVmMapping {
    base: NonNull<u8>,
    size: usize,
}

unsafe impl Send for LinuxVmMapping {}
unsafe impl Sync for LinuxVmMapping {}

impl LinuxVmMapping {
    /// Allocates a page-aligned `PROT_READ | PROT_WRITE` anonymous mapping.
    pub fn map_rw(min_bytes: usize) -> Result<Self, AlError> {
        Self::map_with_prot(None, min_bytes, LinuxVmProt::ReadWrite)
    }

    /// Allocates a page-aligned anonymous mapping with `prot`, honoring `preferred_addr` if free.
    pub fn map_with_prot(
        preferred_addr: Option<u64>,
        min_bytes: usize,
        prot: LinuxVmProt,
    ) -> Result<Self, AlError> {
        Self::map_with_prot_aligned(preferred_addr, min_bytes, PAGE_SIZE, prot)
    }

    /// Allocates an anonymous mapping aligned to `align` (at least `PAGE_SIZE`, power of two)
    /// with `prot`, honoring `preferred_addr` if aligned and free.
    pub fn map_with_prot_aligned(
        preferred_addr: Option<u64>,
        min_bytes: usize,
        align: usize,
        prot: LinuxVmProt,
    ) -> Result<Self, AlError> {
        let align = align
            .max(PAGE_SIZE)
            .checked_next_power_of_two()
            .ok_or_else(|| backend_error("mmap alignment overflow"))?;
        let size = min_bytes
            .max(1)
            .checked_add(PAGE_SIZE - 1)
            .map(|v| v & !(PAGE_SIZE - 1))
            .ok_or_else(|| backend_error("mmap size overflow"))?;
        let posix_prot = prot.to_posix();
        if let Some(pref) = preferred_addr.filter(|&a| a != 0 && (a as usize) % align == 0) {
            // SAFETY: anonymous mapping at non-clobbering fixed hint; MAP_FIXED_NOREPLACE never
            // overwrites existing host mappings.
            let fixed = unsafe {
                mmap(
                    pref as usize as *mut c_void,
                    size,
                    posix_prot,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if fixed != MAP_FAILED && !fixed.is_null() {
                let base = NonNull::new(fixed.cast::<u8>())
                    .ok_or_else(|| backend_error("mmap returned null pointer"))?;
                return Ok(Self { base, size });
            }
        }
        let extra = align.saturating_sub(PAGE_SIZE);
        let over_size = size
            .checked_add(extra)
            .ok_or_else(|| backend_error("mmap aligned size overflow"))?;
        // SAFETY: anonymous private mapping with `fd = -1`.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                over_size,
                posix_prot,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == MAP_FAILED || raw.is_null() {
            return Err(backend_error(format!(
                "mmap({size} bytes, align=0x{align:x}, prot=0x{posix_prot:x}) failed"
            )));
        }
        let raw_addr = raw as usize;
        let Some(aligned_addr) = raw_addr.checked_add(align - 1).map(|v| v & !(align - 1)) else {
            // SAFETY: unmapping `raw` on arithmetic overflow before returning error.
            unsafe {
                let _ = munmap(raw, over_size);
            }
            return Err(backend_error("mmap aligned address overflow"));
        };
        let Some(suffix_start) = aligned_addr.checked_add(size) else {
            // SAFETY: unmapping `raw` on arithmetic overflow before returning error.
            unsafe {
                let _ = munmap(raw, over_size);
            }
            return Err(backend_error("mmap aligned end overflow"));
        };
        let Some(raw_end) = raw_addr.checked_add(over_size) else {
            // SAFETY: unmapping `raw` on arithmetic overflow before returning error.
            unsafe {
                let _ = munmap(raw, over_size);
            }
            return Err(backend_error("mmap raw end overflow"));
        };
        let prefix = aligned_addr.saturating_sub(raw_addr);
        if prefix > 0 {
            // SAFETY: unmapping unused unaligned head slice outside the retained span.
            unsafe {
                let _ = munmap(raw, prefix);
            }
        }
        if raw_end > suffix_start {
            // SAFETY: unmapping unused unaligned tail slice outside the retained span.
            unsafe {
                let _ = munmap(suffix_start as *mut c_void, raw_end - suffix_start);
            }
        }
        let base = NonNull::new(aligned_addr as *mut u8)
            .ok_or_else(|| backend_error("mmap aligned address was null"))?;
        Ok(Self { base, size })
    }

    /// Maps `min_bytes` of `fd` at page-aligned `offset` with `MAP_SHARED` aligned to `align`.
    /// Multiple views of the same `fd` (including anonymous `memfd_create` mappings) share live
    /// physical pages directly through the kernel page cache.
    pub fn map_shared_fd_aligned(
        preferred_addr: Option<u64>,
        fd: i32,
        offset: u64,
        min_bytes: usize,
        align: usize,
        prot: LinuxVmProt,
    ) -> Result<Self, AlError> {
        let offset_isize = isize::try_from(offset)
            .map_err(|_| backend_error("map_shared_fd_aligned offset exceeds isize::MAX"))?;
        if fd < 0 || (offset as usize) % PAGE_SIZE != 0 {
            return Err(backend_error("map_shared_fd_aligned invalid fd or offset"));
        }
        let align = align
            .max(PAGE_SIZE)
            .checked_next_power_of_two()
            .ok_or_else(|| backend_error("mmap alignment overflow"))?;
        let size = min_bytes
            .max(1)
            .checked_add(PAGE_SIZE - 1)
            .map(|v| v & !(PAGE_SIZE - 1))
            .ok_or_else(|| backend_error("mmap size overflow"))?;
        let posix_prot = prot.to_posix();
        let reserved =
            Self::map_with_prot_aligned(preferred_addr, size, align, LinuxVmProt::NoAccess)?;
        let addr = reserved.base_addr();
        // SAFETY: `reserved` owns `[addr, addr + size)` exclusively in this process; `MAP_FIXED`
        // replaces only that reserved region with a shared mapping of `fd` at `offset`.
        let mapped = unsafe {
            mmap(
                addr as usize as *mut c_void,
                size,
                posix_prot,
                MAP_SHARED | MAP_FIXED,
                fd,
                offset_isize,
            )
        };
        if mapped == MAP_FAILED || mapped.is_null() {
            return Err(backend_error(format!(
                "mmap(MAP_SHARED, fd={fd}, off=0x{offset:x}, size={size}) failed"
            )));
        }
        Ok(reserved)
    }

    /// Creates an anonymous shared backing file via `memfd_create` sized to `size` bytes.
    pub fn create_anon_shared_file(size: usize) -> Result<std::fs::File, AlError> {
        use std::os::unix::io::FromRawFd;
        let aligned = size
            .max(PAGE_SIZE)
            .checked_add(PAGE_SIZE - 1)
            .map(|v| v & !(PAGE_SIZE - 1))
            .ok_or_else(|| backend_error("memfd size overflow"))?;
        if i64::try_from(aligned).is_err() {
            return Err(backend_error("memfd size exceeds i64::MAX"));
        }
        let name = b"al_anon_section\0";
        // SAFETY: `name` is a valid NUL-terminated C string; `MFD_CLOEXEC` prevents fd leaks.
        let fd = unsafe { syscall(SYS_MEMFD_CREATE, name.as_ptr(), MFD_CLOEXEC) };
        if fd < 0 {
            return Err(backend_error("memfd_create failed"));
        }
        // SAFETY: `fd` is a newly created, uniquely owned file descriptor.
        let file = unsafe { std::fs::File::from_raw_fd(fd as i32) };
        file.set_len(aligned as u64)
            .map_err(|e| backend_error(format!("memfd set_len({aligned}) failed: {e}")))?;
        Ok(file)
    }

    /// Changes page protection over `[offset, offset + len)` via `mprotect` (never `RWX`).
    pub fn protect_range(
        &self,
        offset: usize,
        len: usize,
        prot: LinuxVmProt,
    ) -> Result<(), AlError> {
        if len == 0 {
            return Ok(());
        }
        let page_off = offset & !(PAGE_SIZE - 1);
        let end = offset
            .checked_add(len)
            .and_then(|v| v.checked_add(PAGE_SIZE - 1))
            .map(|v| v & !(PAGE_SIZE - 1))
            .ok_or_else(|| backend_error("mprotect range overflow"))?;
        if end > self.size {
            return Err(backend_error(format!(
                "mprotect range 0x{page_off:x}..0x{end:x} exceeds mapping size 0x{:x}",
                self.size
            )));
        }
        // SAFETY: `[base + page_off, base + end)` lies strictly inside this `mmap` region.
        let rc = unsafe {
            mprotect(
                self.base.as_ptr().add(page_off).cast::<c_void>(),
                end - page_off,
                prot.to_posix(),
            )
        };
        if rc != 0 {
            return Err(backend_error(format!(
                "mprotect(0x{:016x}, 0x{:x}, prot={prot:?}) failed",
                self.base_addr() + page_off as u64,
                end - page_off
            )));
        }
        Ok(())
    }

    #[must_use]
    pub fn base_addr(&self) -> u64 {
        self.base.as_ptr() as usize as u64
    }

    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: mapping is valid for `self.size` bytes.
        unsafe { slice::from_raw_parts(self.base.as_ptr(), self.size) }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: mapping is exclusively owned by `&mut self` for `self.size` bytes.
        unsafe { slice::from_raw_parts_mut(self.base.as_ptr(), self.size) }
    }
}

impl Drop for LinuxVmMapping {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.size` come directly from `mmap`.
        unsafe {
            let _ = munmap(self.base.as_ptr().cast::<c_void>(), self.size);
        }
    }
}

/// Applies `mprotect` to an existing guest virtual memory span `[addr, addr + size)` without `RWX`.
pub fn linux_mprotect_range(addr: u64, size: usize, prot: LinuxVmProt) -> Result<(), AlError> {
    if addr == 0 || size == 0 {
        return Ok(());
    }
    let start = (addr as usize) & !(PAGE_SIZE - 1);
    let end = (addr as usize)
        .checked_add(size)
        .and_then(|v| v.checked_add(PAGE_SIZE - 1))
        .map(|v| v & !(PAGE_SIZE - 1))
        .ok_or_else(|| backend_error("linux_mprotect_range overflow"))?;
    // SAFETY: caller passes a guest-owned `mmap` virtual range.
    let rc = unsafe { mprotect(start as *mut c_void, end - start, prot.to_posix()) };
    if rc != 0 {
        return Err(backend_error(format!(
            "mprotect(0x{start:016x}, 0x{:x}, prot={prot:?}) failed",
            end - start
        )));
    }
    Ok(())
}

/// Pure parser helper: counts any VMA overlapping `ranges` in `/proc/self/maps` text that grants
/// both write (`w`) and execute (`x`) permissions (`W^X` violation count; must always be `0`).
#[must_use]
pub fn count_rwx_mappings_in_maps_text(maps: &str, ranges: &[(u64, usize)]) -> u64 {
    let mut violations = 0u64;
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range_str) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        if !(perms.contains('w') && perms.contains('x')) {
            continue;
        }
        let Some((low_s, high_s)) = range_str.split_once('-') else {
            continue;
        };
        let (Ok(low), Ok(high)) = (
            u64::from_str_radix(low_s, 16),
            u64::from_str_radix(high_s, 16),
        ) else {
            continue;
        };
        if low >= high {
            continue;
        }
        if ranges.iter().any(|&(r_start, r_len)| {
            r_len > 0 && low < r_start.saturating_add(r_len as u64) && high > r_start
        }) {
            violations = violations.saturating_add(1);
        }
    }
    violations
}

/// Counts any OS VMA overlapping `ranges` in `/proc/self/maps` that grants both write (`w`) and
/// execute (`x`) permissions (`W^X` violation count; must always be `0`).
pub fn count_rwx_mappings_in_proc_maps(ranges: &[(u64, usize)]) -> Result<u64, AlError> {
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    Ok(count_rwx_mappings_in_maps_text(&maps, ranges))
}

/// Pure parser helper: extracts the `/proc/self/maps` permission string for `addr` from `maps`.
#[must_use]
pub fn parse_proc_maps_perms_in_text(maps: &str, addr: u64) -> Option<String> {
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range_str) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        let Some((low_s, high_s)) = range_str.split_once('-') else {
            continue;
        };
        let (Ok(low), Ok(high)) = (
            u64::from_str_radix(low_s, 16),
            u64::from_str_radix(high_s, 16),
        ) else {
            continue;
        };
        if low < high && (low..high).contains(&addr) {
            return Some(perms.to_owned());
        }
    }
    None
}

/// Reads the `/proc/self/maps` permission string (e.g. `"r-xp"`, `"r--p"`, `"rw-p"`) for `addr`.
pub fn proc_maps_perms_for(addr: u64) -> Result<Option<String>, AlError> {
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    Ok(parse_proc_maps_perms_in_text(&maps, addr))
}

// ---- Clean Non-Local Exit Guard (`ExitProcess` / `ExitThread`) ----

/// Register save block used by `al_guest_call_trampoline` / `al_guest_longjmp`.
#[repr(C)]
#[derive(Default)]
struct GuestExitJumpBuf {
    regs: [u64; 8],
    _mxcsr: u32,
    _pad: u32,
}

/// Result of executing a Win64 guest function guarded by [`call_win64_with_exit_guard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestCallOutcome {
    Returned(u32),
    ExitedViaJump(u32),
}

const MAX_GUEST_JUMP_SLOTS: usize = 128;

struct JumpSlot {
    tid: AtomicI64,
    buf_ptr: AtomicU64,
}

impl JumpSlot {
    const fn new() -> Self {
        Self {
            tid: AtomicI64::new(0),
            buf_ptr: AtomicU64::new(0),
        }
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_JUMP_SLOT: JumpSlot = JumpSlot::new();
static GUEST_JUMP_SLOTS: [JumpSlot; MAX_GUEST_JUMP_SLOTS] = [EMPTY_JUMP_SLOT; MAX_GUEST_JUMP_SLOTS];

fn register_thread_jump_buf(tid: i64, buf_ptr: u64) -> Option<usize> {
    for (idx, slot) in GUEST_JUMP_SLOTS.iter().enumerate() {
        if slot
            .tid
            .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            slot.buf_ptr.store(buf_ptr, Ordering::Release);
            return Some(idx);
        }
    }
    None
}

fn lookup_thread_jump_buf(tid: i64) -> u64 {
    for slot in &GUEST_JUMP_SLOTS {
        if slot.tid.load(Ordering::Acquire) == tid {
            let ptr = slot.buf_ptr.load(Ordering::Acquire);
            if ptr != 0 {
                return ptr;
            }
        }
    }
    0
}

struct JumpSlotGuard {
    slot_idx: Option<usize>,
    prev_ptr: u64,
}

impl Drop for JumpSlotGuard {
    fn drop(&mut self) {
        if let Some(idx) = self.slot_idx {
            GUEST_JUMP_SLOTS[idx]
                .buf_ptr
                .store(self.prev_ptr, Ordering::Release);
            if self.prev_ptr == 0 {
                GUEST_JUMP_SLOTS[idx].tid.store(0, Ordering::Release);
            }
        }
    }
}

/// Calls a Win64 guest function pointer `func_addr(arg)` under an exit-jump guard so
/// `ExitProcess` / `ExitThread` / `exit` / unhandled guest faults unwind back cleanly with
/// `exit_code` without terminating the host process.
///
/// # Safety
/// `func_addr` must point to a valid executable Win64 `extern "win64"` entry or thread procedure.
pub unsafe fn call_win64_with_exit_guard(func_addr: u64, arg: u64) -> GuestCallOutcome {
    let tid = syscall(SYS_GETTID);
    let mut buf = Box::new(GuestExitJumpBuf::default());
    let buf_ptr = (&raw mut *buf) as usize as u64;

    let mut existing_slot = None;
    let mut prev_ptr = 0u64;
    for (idx, slot) in GUEST_JUMP_SLOTS.iter().enumerate() {
        if slot.tid.load(Ordering::Acquire) == tid {
            existing_slot = Some(idx);
            prev_ptr = slot.buf_ptr.swap(buf_ptr, Ordering::AcqRel);
            break;
        }
    }
    let guard = if let Some(idx) = existing_slot {
        JumpSlotGuard {
            slot_idx: Some(idx),
            prev_ptr,
        }
    } else {
        JumpSlotGuard {
            slot_idx: register_thread_jump_buf(tid, buf_ptr),
            prev_ptr: 0,
        }
    };

    let packed = al_guest_call_trampoline(&raw mut *buf, func_addr, arg);
    drop(guard);
    let code = (packed & 0xFFFF_FFFF) as u32;
    if (packed >> 32) != 0 {
        GuestCallOutcome::ExitedViaJump(code)
    } else {
        GuestCallOutcome::Returned(code)
    }
}

/// Cleanly exits the currently executing guest Win64 entry/thread on Linux back to
/// [`call_win64_with_exit_guard`].
///
/// # Safety
/// Must be called from a thread currently inside [`call_win64_with_exit_guard`], with no Rust RAII
/// values needing destructors between the guest entry frame and the caller.
pub unsafe fn exit_current_guest_thread(code: u32) -> ! {
    let tid = syscall(SYS_GETTID);
    let buf_ptr = lookup_thread_jump_buf(tid);
    if buf_ptr != 0 {
        al_guest_longjmp(buf_ptr as usize as *const GuestExitJumpBuf, code);
    }
    std::process::abort()
}

// ---- `SIGSEGV` / `SIGBUS` `PAGE_GUARD` & VEH Signal-Handler Bridge ----

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SigAction {
    sa_sigaction: usize,
    sa_mask: [u64; 16],
    sa_flags: i32,
    sa_restorer: usize,
}

#[repr(C)]
struct SigInfo {
    si_signo: i32,
    si_errno: i32,
    si_code: i32,
    _pad0: i32,
    si_addr: u64,
}

#[repr(C)]
struct UContext {
    uc_flags: u64,
    uc_link: *mut c_void,
    uc_stack_sp: *mut c_void,
    uc_stack_flags: i32,
    _uc_stack_pad: i32,
    uc_stack_size: usize,
    // `uc_mcontext.gregs` begins at exact byte offset 40 on x86_64 Linux.
    gregs: [i64; 23],
}

/// Windows x64 `EXCEPTION_RECORD` (`152` bytes) passed to guest `AddVectoredExceptionHandler` callbacks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Win64ExceptionRecord {
    pub exception_code: u32,
    pub exception_flags: u32,
    pub exception_record: u64,
    pub exception_address: u64,
    pub number_parameters: u32,
    pub _pad: u32,
    pub exception_information: [u64; 15],
}

/// Windows x64 `CONTEXT` (`1232` bytes, 16-byte aligned) passed to guest VEH callbacks.
#[repr(C, align(16))]
pub struct Win64Context {
    pub raw: [u8; 1232],
}

impl Win64Context {
    fn new_zeroed() -> Self {
        Self { raw: [0; 1232] }
    }

    fn write_u16(&mut self, off: usize, v: u16) {
        if let Some(dst) = self.raw.get_mut(off..off + 2) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }

    fn write_u32(&mut self, off: usize, v: u32) {
        if let Some(dst) = self.raw.get_mut(off..off + 4) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }

    fn read_u32(&self, off: usize) -> u32 {
        match self.raw.get(off..off + 4) {
            Some([b0, b1, b2, b3]) => u32::from_le_bytes([*b0, *b1, *b2, *b3]),
            _ => 0,
        }
    }

    fn write_u64(&mut self, off: usize, v: u64) {
        if let Some(dst) = self.raw.get_mut(off..off + 8) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }

    fn read_u64(&self, off: usize) -> u64 {
        match self.raw.get(off..off + 8) {
            Some([b0, b1, b2, b3, b4, b5, b6, b7]) => {
                u64::from_le_bytes([*b0, *b1, *b2, *b3, *b4, *b5, *b6, *b7])
            }
            _ => 0,
        }
    }
}

/// Windows x64 `EXCEPTION_POINTERS` passed as `RCX` to `PVECTORED_EXCEPTION_HANDLER`.
#[repr(C)]
pub struct Win64ExceptionPointers {
    pub exception_record: *mut Win64ExceptionRecord,
    pub context_record: *mut Win64Context,
}

const MAX_GUARD_PAGES: usize = 4096;
const GUARD_SLOT_CLAIMED: u64 = 1;
const MAX_GUEST_VEH_HANDLERS: usize = 64;
const VEH_BANKS: usize = 4;

struct GuardPageSlot {
    page_base: AtomicU64,
    underlying_prot: AtomicU8,
}

impl GuardPageSlot {
    const fn new() -> Self {
        Self {
            page_base: AtomicU64::new(0),
            underlying_prot: AtomicU8::new(0),
        }
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_GUARD_SLOT: GuardPageSlot = GuardPageSlot::new();
static GUARD_PAGES: [GuardPageSlot; MAX_GUARD_PAGES] = [EMPTY_GUARD_SLOT; MAX_GUARD_PAGES];
static GUARD_FAULTS_HANDLED: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct VehEntry {
    handle: usize,
    func: usize,
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO_VEH_PTR: AtomicUsize = AtomicUsize::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_VEH_BANK: [AtomicUsize; MAX_GUEST_VEH_HANDLERS] =
    [ZERO_VEH_PTR; MAX_GUEST_VEH_HANDLERS];
static GUEST_VEH_BANKS: [[AtomicUsize; MAX_GUEST_VEH_HANDLERS]; VEH_BANKS] =
    [EMPTY_VEH_BANK; VEH_BANKS];
static GUEST_VEH_ACTIVE_BANK: AtomicUsize = AtomicUsize::new(0);
static GUEST_VEH_NEXT_HANDLE: AtomicUsize = AtomicUsize::new(1);
static GUEST_VEH_WRITER: OnceLock<Mutex<Vec<VehEntry>>> = OnceLock::new();
static GUEST_UEF_FILTER: AtomicUsize = AtomicUsize::new(0);

struct SignalState {
    ref_count: usize,
    old_segv: SigAction,
    old_bus: SigAction,
    old_ill: SigAction,
}

static SIGNAL_INSTALL_LOCK: OnceLock<Mutex<SignalState>> = OnceLock::new();
static OLD_SIGSEGV_PTR: AtomicUsize = AtomicUsize::new(0);
static OLD_SIGBUS_PTR: AtomicUsize = AtomicUsize::new(0);
static OLD_SIGILL_PTR: AtomicUsize = AtomicUsize::new(0);

/// Registers `[addr, addr + size)` page-aligned `PAGE_GUARD` emulation entries and marks their
/// OS pages `PROT_NONE` so the next access fires `SIGSEGV` -> `EXCEPTION_GUARD_PAGE` once.
pub fn register_guard_pages(
    addr: u64,
    size: usize,
    underlying: LinuxVmProt,
) -> Result<(), AlError> {
    if addr == 0 || size == 0 {
        return Ok(());
    }
    let start = (addr as usize) & !(PAGE_SIZE - 1);
    let end = (addr as usize)
        .checked_add(size)
        .and_then(|v| v.checked_add(PAGE_SIZE - 1))
        .map(|v| v & !(PAGE_SIZE - 1))
        .ok_or_else(|| backend_error("register_guard_pages overflow"))?;
    let page_count = (end - start) / PAGE_SIZE;
    if page_count > MAX_GUARD_PAGES {
        return Err(backend_error(format!(
            "register_guard_pages requested {page_count} pages (max {MAX_GUARD_PAGES})"
        )));
    }
    let mut page = start;
    while page < end {
        let page_u64 = page as u64;
        let mut inserted = false;
        // First check if this page already has an armed slot we can update in place.
        for slot in &GUARD_PAGES {
            if slot.page_base.load(Ordering::Acquire) == page_u64
                && slot
                    .page_base
                    .compare_exchange(
                        page_u64,
                        GUARD_SLOT_CLAIMED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                slot.underlying_prot
                    .store(underlying as u8, Ordering::Release);
                slot.page_base.store(page_u64, Ordering::Release);
                inserted = true;
                break;
            }
        }
        if !inserted {
            for slot in &GUARD_PAGES {
                if slot.page_base.load(Ordering::Acquire) == 0
                    && slot
                        .page_base
                        .compare_exchange(
                            0,
                            GUARD_SLOT_CLAIMED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                {
                    slot.underlying_prot
                        .store(underlying as u8, Ordering::Release);
                    slot.page_base.store(page_u64, Ordering::Release);
                    inserted = true;
                    break;
                }
            }
        }
        if !inserted {
            unregister_guard_pages(start as u64, page.saturating_sub(start));
            return Err(backend_error("PAGE_GUARD slot table full"));
        }
        // SAFETY: `page` is page-aligned inside guest-owned virtual memory.
        let rc = unsafe { mprotect(page as *mut c_void, PAGE_SIZE, PROT_NONE) };
        if rc != 0 {
            unregister_guard_pages(start as u64, (page - start).saturating_add(PAGE_SIZE));
            return Err(backend_error(format!(
                "mprotect(PROT_NONE) for PAGE_GUARD at 0x{page:016x} failed"
            )));
        }
        page += PAGE_SIZE;
    }
    Ok(())
}

/// Removes any `PAGE_GUARD` registrations overlapping `[addr, addr + size)`.
pub fn unregister_guard_pages(addr: u64, size: usize) {
    if addr == 0 || size == 0 {
        return;
    }
    let start = addr & !((PAGE_SIZE - 1) as u64);
    let end = addr
        .saturating_add(size as u64)
        .checked_add((PAGE_SIZE - 1) as u64)
        .map_or(u64::MAX, |v| v & !((PAGE_SIZE - 1) as u64));
    for slot in &GUARD_PAGES {
        let p = slot.page_base.load(Ordering::Acquire);
        if p >= start && p < end {
            let _ = slot
                .page_base
                .compare_exchange(p, 0, Ordering::AcqRel, Ordering::Acquire);
        }
    }
}

/// Returns `true` if the page containing `addr` currently has an armed `PAGE_GUARD` entry.
#[must_use]
pub fn is_guard_page_armed(addr: u64) -> bool {
    if addr == 0 {
        return false;
    }
    let page = addr & !((PAGE_SIZE - 1) as u64);
    GUARD_PAGES
        .iter()
        .any(|slot| slot.page_base.load(Ordering::Acquire) == page)
}

fn publish_veh_list(list: &[VehEntry]) {
    let next_bank = (GUEST_VEH_ACTIVE_BANK.load(Ordering::Acquire) + 1) % VEH_BANKS;
    for (i, slot) in GUEST_VEH_BANKS[next_bank].iter().enumerate() {
        let fn_ptr = list.get(i).map_or(0, |e| e.func);
        slot.store(fn_ptr, Ordering::Release);
    }
    GUEST_VEH_ACTIVE_BANK.store(next_bank, Ordering::Release);
}

/// Registers a guest Win64 VEH callback (`AddVectoredExceptionHandler`) in the signal bridge.
pub fn register_guest_veh(first: u32, handler: usize) -> usize {
    if handler == 0 {
        return 0;
    }
    let lock = GUEST_VEH_WRITER.get_or_init(|| Mutex::new(Vec::new()));
    let mut list = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if list.len() >= MAX_GUEST_VEH_HANDLERS {
        return 0;
    }
    let seq = GUEST_VEH_NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
    let handle = 0x7E00_0000usize.wrapping_add(seq);
    let entry = VehEntry {
        handle,
        func: handler,
    };
    if first != 0 {
        list.insert(0, entry);
    } else {
        list.push(entry);
    }
    publish_veh_list(&list);
    handle
}

/// Removes a guest Win64 VEH callback (`RemoveVectoredExceptionHandler`) from the signal bridge.
pub fn unregister_guest_veh(handle: usize) -> u32 {
    if handle == 0 {
        return 0;
    }
    let lock = GUEST_VEH_WRITER.get_or_init(|| Mutex::new(Vec::new()));
    let mut list = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before = list.len();
    list.retain(|e| e.handle != handle && e.func != handle);
    if list.len() == before {
        return 0;
    }
    publish_veh_list(&list);
    1
}

/// Clears all guest VEH handlers (called on guest teardown).
pub fn clear_guest_veh_handlers() {
    let lock = GUEST_VEH_WRITER.get_or_init(|| Mutex::new(Vec::new()));
    let mut list = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    list.clear();
    publish_veh_list(&list);
    GUEST_UEF_FILTER.store(0, Ordering::Release);
}

/// Registers a guest Win64 top-level `SetUnhandledExceptionFilter` callback, returning the prior one.
pub fn register_guest_unhandled_filter(filter: usize) -> usize {
    GUEST_UEF_FILTER.swap(filter, Ordering::AcqRel)
}

/// Snapshot of the first unhandled guest CPU fault captured inside `guest_signal_handler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawUnhandledFault {
    pub signal: i32,
    pub exception_code: u32,
    pub tid: i64,
    pub rip: u64,
    pub fault_addr: u64,
    pub access_type: Option<u64>,
    pub rsp: u64,
    pub rbp: u64,
}

static LAST_FAULT_RECORDED: AtomicBool = AtomicBool::new(false);
static LAST_FAULT_SIG: AtomicI32 = AtomicI32::new(0);
static LAST_FAULT_CODE: AtomicU32 = AtomicU32::new(0);
static LAST_FAULT_TID: AtomicI64 = AtomicI64::new(0);
static LAST_FAULT_RIP: AtomicU64 = AtomicU64::new(0);
static LAST_FAULT_ADDR: AtomicU64 = AtomicU64::new(0);
static LAST_FAULT_ACCESS: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_FAULT_RSP: AtomicU64 = AtomicU64::new(0);
static LAST_FAULT_RBP: AtomicU64 = AtomicU64::new(0);

/// Clears any previously captured unhandled guest CPU fault snapshot.
pub fn clear_last_unhandled_fault() {
    LAST_FAULT_RECORDED.store(false, Ordering::Release);
}

/// Returns and clears the first unhandled guest CPU fault captured since the last reset.
#[must_use]
pub fn take_last_unhandled_fault() -> Option<RawUnhandledFault> {
    if !LAST_FAULT_RECORDED.load(Ordering::Acquire) {
        return None;
    }
    let raw_access = LAST_FAULT_ACCESS.load(Ordering::Acquire);
    let fault = RawUnhandledFault {
        signal: LAST_FAULT_SIG.load(Ordering::Acquire),
        exception_code: LAST_FAULT_CODE.load(Ordering::Acquire),
        tid: LAST_FAULT_TID.load(Ordering::Acquire),
        rip: LAST_FAULT_RIP.load(Ordering::Acquire),
        fault_addr: LAST_FAULT_ADDR.load(Ordering::Acquire),
        access_type: if raw_access == u64::MAX {
            None
        } else {
            Some(raw_access)
        },
        rsp: LAST_FAULT_RSP.load(Ordering::Acquire),
        rbp: LAST_FAULT_RBP.load(Ordering::Acquire),
    };
    LAST_FAULT_RECORDED.store(false, Ordering::Release);
    Some(fault)
}

/// Number of `PAGE_GUARD` faults emulated by [`GuestSignalBridge`] so far.
#[must_use]
pub fn guard_faults_emulated() -> u64 {
    GUARD_FAULTS_HANDLED.load(Ordering::Relaxed)
}

fn take_guard_page_prot(fault_page: u64) -> Option<LinuxVmProt> {
    if fault_page < PAGE_SIZE as u64 {
        return None;
    }
    for slot in &GUARD_PAGES {
        if slot.page_base.load(Ordering::Acquire) == fault_page
            && slot
                .page_base
                .compare_exchange(
                    fault_page,
                    GUARD_SLOT_CLAIMED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
        {
            // Read `underlying_prot` while the slot is claimed so a concurrent
            // `register_guard_pages` cannot reuse and overwrite this slot mid-read.
            let prot_u8 = slot.underlying_prot.load(Ordering::Acquire);
            slot.page_base.store(0, Ordering::Release);
            return Some(LinuxVmProt::from_u8(prot_u8));
        }
    }
    None
}

unsafe fn populate_win64_context_from_ucontext(ctx: &mut Win64Context, uc: &UContext) {
    ctx.write_u32(0x30, 0x0010_000B); // CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER
    ctx.write_u32(0x34, 0x1F80); // default x64 MXCSR
    ctx.write_u16(0x38, 0x0033); // x64 64-bit CS
    ctx.write_u16(0x42, 0x002B); // x64 64-bit SS
    ctx.write_u32(0x44, uc.gregs[REG_EFL] as u32);
    ctx.write_u64(0x78, uc.gregs[REG_RAX] as u64);
    ctx.write_u64(0x80, uc.gregs[REG_RCX] as u64);
    ctx.write_u64(0x88, uc.gregs[REG_RDX] as u64);
    ctx.write_u64(0x90, uc.gregs[REG_RBX] as u64);
    ctx.write_u64(0x98, uc.gregs[REG_RSP] as u64);
    ctx.write_u64(0xA0, uc.gregs[REG_RBP] as u64);
    ctx.write_u64(0xA8, uc.gregs[REG_RSI] as u64);
    ctx.write_u64(0xB0, uc.gregs[REG_RDI] as u64);
    ctx.write_u64(0xB8, uc.gregs[REG_R8] as u64);
    ctx.write_u64(0xC0, uc.gregs[REG_R9] as u64);
    ctx.write_u64(0xC8, uc.gregs[REG_R10] as u64);
    ctx.write_u64(0xD0, uc.gregs[REG_R11] as u64);
    ctx.write_u64(0xD8, uc.gregs[REG_R12] as u64);
    ctx.write_u64(0xE0, uc.gregs[REG_R13] as u64);
    ctx.write_u64(0xE8, uc.gregs[REG_R14] as u64);
    ctx.write_u64(0xF0, uc.gregs[REG_R15] as u64);
    ctx.write_u64(0xF8, uc.gregs[REG_RIP] as u64);
}

unsafe fn apply_win64_context_to_ucontext(uc: &mut UContext, ctx: &Win64Context) {
    uc.gregs[REG_EFL] = i64::from(ctx.read_u32(0x44));
    uc.gregs[REG_RAX] = ctx.read_u64(0x78) as i64;
    uc.gregs[REG_RCX] = ctx.read_u64(0x80) as i64;
    uc.gregs[REG_RDX] = ctx.read_u64(0x88) as i64;
    uc.gregs[REG_RBX] = ctx.read_u64(0x90) as i64;
    uc.gregs[REG_RSP] = ctx.read_u64(0x98) as i64;
    uc.gregs[REG_RBP] = ctx.read_u64(0xA0) as i64;
    uc.gregs[REG_RSI] = ctx.read_u64(0xA8) as i64;
    uc.gregs[REG_RDI] = ctx.read_u64(0xB0) as i64;
    uc.gregs[REG_R8] = ctx.read_u64(0xB8) as i64;
    uc.gregs[REG_R9] = ctx.read_u64(0xC0) as i64;
    uc.gregs[REG_R10] = ctx.read_u64(0xC8) as i64;
    uc.gregs[REG_R11] = ctx.read_u64(0xD0) as i64;
    uc.gregs[REG_R12] = ctx.read_u64(0xD8) as i64;
    uc.gregs[REG_R13] = ctx.read_u64(0xE0) as i64;
    uc.gregs[REG_R14] = ctx.read_u64(0xE8) as i64;
    uc.gregs[REG_R15] = ctx.read_u64(0xF0) as i64;
    uc.gregs[REG_RIP] = ctx.read_u64(0xF8) as i64;
}

unsafe fn dispatch_guest_veh(
    code: u32,
    fault_addr: u64,
    access_type: u64,
    uc: &mut UContext,
) -> bool {
    let bank = GUEST_VEH_ACTIVE_BANK.load(Ordering::Acquire) % VEH_BANKS;
    let first_veh = GUEST_VEH_BANKS[bank][0].load(Ordering::Acquire);
    let uef = GUEST_UEF_FILTER.load(Ordering::Acquire);
    if first_veh == 0 && uef == 0 {
        return false;
    }
    let mut rec = Win64ExceptionRecord {
        exception_code: code,
        exception_flags: 0,
        exception_record: 0,
        exception_address: uc.gregs[REG_RIP] as u64,
        number_parameters: if code == EXCEPTION_ILLEGAL_INSTRUCTION {
            0
        } else {
            2
        },
        _pad: 0,
        exception_information: [0; 15],
    };
    if code != EXCEPTION_ILLEGAL_INSTRUCTION {
        rec.exception_information[0] = access_type;
        rec.exception_information[1] = fault_addr;
    }

    let mut ctx = Win64Context::new_zeroed();
    populate_win64_context_from_ucontext(&mut ctx, uc);
    let mut ptrs = Win64ExceptionPointers {
        exception_record: &raw mut rec,
        context_record: &raw mut ctx,
    };

    for slot in &GUEST_VEH_BANKS[bank] {
        let addr = slot.load(Ordering::Acquire);
        if addr == 0 {
            break;
        }
        let handler: unsafe extern "win64" fn(*mut Win64ExceptionPointers) -> i32 =
            std::mem::transmute(addr);
        let disposition = handler(&raw mut ptrs);
        if disposition == EXCEPTION_CONTINUE_EXECUTION {
            apply_win64_context_to_ucontext(uc, &ctx);
            return true;
        }
    }
    if uef != 0 && code != EXCEPTION_GUARD_PAGE {
        let filter: unsafe extern "win64" fn(*mut Win64ExceptionPointers) -> i32 =
            std::mem::transmute(uef);
        if filter(&raw mut ptrs) == EXCEPTION_CONTINUE_EXECUTION {
            apply_win64_context_to_ucontext(uc, &ctx);
            return true;
        }
    }
    false
}

/// Dispatches a software `RaiseException` to registered guest Win64 VEH handlers.
///
/// Returns `true` if a handler returned `EXCEPTION_CONTINUE_EXECUTION` (`-1`).
///
/// # Safety
/// `exc_record_ptr` must point to a valid 152-byte Windows x64 `EXCEPTION_RECORD` and
/// `ctx_ptr` must point to a valid `CONTEXT` buffer for the duration of the callback.
pub unsafe fn dispatch_guest_veh_pointers(exc_record_ptr: *mut u8, ctx_ptr: *mut u8) -> bool {
    if exc_record_ptr.is_null() || ctx_ptr.is_null() {
        return false;
    }
    let bank = GUEST_VEH_ACTIVE_BANK.load(Ordering::Acquire) % VEH_BANKS;
    let first_veh = GUEST_VEH_BANKS[bank][0].load(Ordering::Acquire);
    if first_veh == 0 {
        return false;
    }
    #[repr(C)]
    struct RawExceptionPointers {
        exception_record: *mut u8,
        context_record: *mut u8,
    }
    let mut ptrs = RawExceptionPointers {
        exception_record: exc_record_ptr,
        context_record: ctx_ptr,
    };
    for slot in &GUEST_VEH_BANKS[bank] {
        let addr = slot.load(Ordering::Acquire);
        if addr == 0 {
            break;
        }
        let handler: unsafe extern "win64" fn(*mut RawExceptionPointers) -> i32 =
            std::mem::transmute(addr);
        if handler(&raw mut ptrs) == EXCEPTION_CONTINUE_EXECUTION {
            return true;
        }
    }
    false
}

unsafe extern "C" fn guest_signal_handler(sig: i32, info: *mut SigInfo, raw_uctx: *mut c_void) {
    if info.is_null() || raw_uctx.is_null() {
        return;
    }
    let uc = &mut *(raw_uctx.cast::<UContext>());
    let fault_addr = if sig == SIGILL && (*info).si_addr == 0 {
        uc.gregs[REG_RIP] as u64
    } else {
        (*info).si_addr
    };
    let fault_page = fault_addr & !((PAGE_SIZE - 1) as u64);
    // Spec: Intel SDM Vol. 3A §4.7 page-fault error code (bit 4 = I/D fetch, bit 1 = W/R write)
    // mapped to Win32 EXCEPTION_ACCESS_VIOLATION ExceptionInformation[0]: 0=read, 1=write, 8=DEP.
    let err = uc.gregs[REG_ERR] as u64;
    let access_type = if (err & 0x10) != 0 {
        8
    } else if (err & 0x02) != 0 {
        1
    } else {
        0
    };

    if sig != SIGILL {
        if let Some(underlying) = take_guard_page_prot(fault_page) {
            let _ = mprotect(
                fault_page as usize as *mut c_void,
                PAGE_SIZE,
                underlying.to_posix(),
            );
            GUARD_FAULTS_HANDLED.fetch_add(1, Ordering::Relaxed);
            let _ = dispatch_guest_veh(EXCEPTION_GUARD_PAGE, fault_addr, access_type, uc);
            return;
        }
    }

    let win_code = if sig == SIGILL {
        EXCEPTION_ILLEGAL_INSTRUCTION
    } else {
        EXCEPTION_ACCESS_VIOLATION
    };

    if dispatch_guest_veh(win_code, fault_addr, access_type, uc) {
        return;
    }

    // If an active guest thread faulted with no VEH handler, cleanly exit via `al_guest_longjmp`
    // after returning from the signal handler so the kernel restores the thread signal mask.
    let tid = syscall(SYS_GETTID);
    let jump_buf = lookup_thread_jump_buf(tid);
    if jump_buf != 0 {
        // Pure atomic stores (async-signal-safe): preserve the first unhandled fault context
        // before longjmp unwinds the stack.
        if LAST_FAULT_RECORDED
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            LAST_FAULT_SIG.store(sig, Ordering::Release);
            LAST_FAULT_CODE.store(win_code, Ordering::Release);
            LAST_FAULT_TID.store(tid, Ordering::Release);
            LAST_FAULT_RIP.store(uc.gregs[REG_RIP] as u64, Ordering::Release);
            LAST_FAULT_ADDR.store(fault_addr, Ordering::Release);
            LAST_FAULT_ACCESS.store(
                if sig == SIGILL { u64::MAX } else { access_type },
                Ordering::Release,
            );
            LAST_FAULT_RSP.store(uc.gregs[REG_RSP] as u64, Ordering::Release);
            LAST_FAULT_RBP.store(uc.gregs[REG_RBP] as u64, Ordering::Release);
        }
        uc.gregs[REG_RDI] = jump_buf as i64;
        uc.gregs[REG_RSI] = i64::from(win_code);
        uc.gregs[REG_RIP] = (al_guest_longjmp as *const () as usize) as i64;
        return;
    }

    let prev_fn = match sig {
        SIGBUS => OLD_SIGBUS_PTR.load(Ordering::Acquire),
        SIGILL => OLD_SIGILL_PTR.load(Ordering::Acquire),
        _ => OLD_SIGSEGV_PTR.load(Ordering::Acquire),
    };
    if prev_fn > 1 {
        let f: unsafe extern "C" fn(i32, *mut SigInfo, *mut c_void) = std::mem::transmute(prev_fn);
        f(sig, info, raw_uctx);
        return;
    }
    let dfl = SigAction::default();
    let _ = sigaction(sig, &raw const dfl, ptr::null_mut());
}

/// Scoped RAII `SIGSEGV` / `SIGBUS` / `SIGILL` handler bridge for guest `PAGE_GUARD` & VEH emulation.
/// Restores prior signal handlers when dropped.
pub struct GuestSignalBridge {
    _private: (),
}

impl GuestSignalBridge {
    /// Installs the refcounted `SIGSEGV` / `SIGBUS` / `SIGILL` bridge on Linux `x86_64`.
    pub fn install() -> Result<Self, AlError> {
        let lock = SIGNAL_INSTALL_LOCK.get_or_init(|| {
            Mutex::new(SignalState {
                ref_count: 0,
                old_segv: SigAction::default(),
                old_bus: SigAction::default(),
                old_ill: SigAction::default(),
            })
        });
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.ref_count == 0 {
            let act = SigAction {
                sa_sigaction: guest_signal_handler as *const () as usize,
                sa_mask: [0; 16],
                sa_flags: SA_SIGINFO | SA_NODEFER,
                sa_restorer: 0,
            };
            let mut old_segv = SigAction::default();
            let mut old_bus = SigAction::default();
            let mut old_ill = SigAction::default();
            // SAFETY: valid `SigAction` pointers for `SIGSEGV`, `SIGBUS`, and `SIGILL`.
            let rc1 = unsafe { sigaction(SIGSEGV, &raw const act, &raw mut old_segv) };
            let rc2 = unsafe { sigaction(SIGBUS, &raw const act, &raw mut old_bus) };
            let rc3 = unsafe { sigaction(SIGILL, &raw const act, &raw mut old_ill) };
            if rc1 != 0 || rc2 != 0 || rc3 != 0 {
                if rc1 == 0 {
                    unsafe {
                        let _ = sigaction(SIGSEGV, &raw const old_segv, ptr::null_mut());
                    }
                }
                if rc2 == 0 {
                    unsafe {
                        let _ = sigaction(SIGBUS, &raw const old_bus, ptr::null_mut());
                    }
                }
                if rc3 == 0 {
                    unsafe {
                        let _ = sigaction(SIGILL, &raw const old_ill, ptr::null_mut());
                    }
                }
                return Err(backend_error(
                    "sigaction(SIGSEGV/SIGBUS/SIGILL) install failed",
                ));
            }
            OLD_SIGSEGV_PTR.store(old_segv.sa_sigaction, Ordering::Release);
            OLD_SIGBUS_PTR.store(old_bus.sa_sigaction, Ordering::Release);
            OLD_SIGILL_PTR.store(old_ill.sa_sigaction, Ordering::Release);
            guard.old_segv = old_segv;
            guard.old_bus = old_bus;
            guard.old_ill = old_ill;
        }
        guard.ref_count = guard
            .ref_count
            .checked_add(1)
            .ok_or_else(|| backend_error("GuestSignalBridge ref_count overflow"))?;
        Ok(Self { _private: () })
    }
}

impl Drop for GuestSignalBridge {
    fn drop(&mut self) {
        if let Some(lock) = SIGNAL_INSTALL_LOCK.get() {
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.ref_count = guard.ref_count.saturating_sub(1);
            if guard.ref_count == 0 {
                let old_segv = guard.old_segv;
                let old_bus = guard.old_bus;
                let old_ill = guard.old_ill;
                // SAFETY: restore original handlers before clearing fallback pointers.
                unsafe {
                    let _ = sigaction(SIGSEGV, &raw const old_segv, ptr::null_mut());
                    let _ = sigaction(SIGBUS, &raw const old_bus, ptr::null_mut());
                    let _ = sigaction(SIGILL, &raw const old_ill, ptr::null_mut());
                }
                OLD_SIGSEGV_PTR.store(0, Ordering::Release);
                OLD_SIGBUS_PTR.store(0, Ordering::Release);
                OLD_SIGILL_PTR.store(0, Ordering::Release);
            }
        }
    }
}

#[cfg(test)]
pub(crate) static LINUX_SIGNAL_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapper::ExecutableThunkArena;
    use al_loader::ImageTlsDirectory64;
    use std::mem::offset_of;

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
    fn peb_and_process_parameter_offsets_match_win64_abi() {
        assert_eq!(
            offset_of!(Peb64, image_base_address),
            PEB_IMAGE_BASE_ADDRESS
        );
        assert_eq!(
            offset_of!(Peb64, process_parameters),
            PEB_PROCESS_PARAMETERS
        );
        assert_eq!(offset_of!(Peb64, process_heap), PEB_PROCESS_HEAP);
        assert_eq!(
            offset_of!(RtlUserProcessParameters64, image_path_name),
            PROC_PARAMS_IMAGE_PATH_NAME
        );
        assert_eq!(
            offset_of!(RtlUserProcessParameters64, command_line),
            PROC_PARAMS_COMMAND_LINE
        );
        assert_eq!(std::mem::size_of::<SigAction>(), 152);
        assert_eq!(offset_of!(SigInfo, si_addr), 16);
        assert_eq!(offset_of!(UContext, gregs), 40);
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
            let here = ptr::addr_of!(local) as u64;
            assert!((read_teb(TEB_STACK_LIMIT)..read_teb(TEB_STACK_BASE)).contains(&here));
        }
        assert_eq!(read_gs_base().unwrap(), before);
    }

    #[test]
    fn guest_code_reads_peb_image_base_process_parameters_and_static_tls() {
        let peb = GuestPeb::new(
            0x0000_7FF6_1000_0000,
            r"C:\Apps\demo.exe",
            r#""C:\Apps\demo.exe" --test"#,
            0xBEEF_0001,
        );
        let plan = StaticTlsPlan {
            directory: ImageTlsDirectory64 {
                start_address_of_raw_data: 0,
                end_address_of_raw_data: 0,
                address_of_index: 0,
                address_of_callbacks: 0,
                size_of_zero_fill: 16,
                characteristics: 0x0070_0000,
            },
            template_data: 0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes().to_vec(),
            zero_fill_bytes: 16,
            index_rva: None,
            callback_vas: Vec::new(),
            callback_rvas: Vec::new(),
        };
        let tls_tmpl = GuestStaticTlsTemplate::from_plan(&plan, 0);
        let _teb = GuestTeb::install_with_context(Some(Arc::clone(&peb)), Some(&tls_tmpl)).unwrap();

        assert_eq!(read_teb(TEB_PEB_POINTER), peb.address());
        // mov rax, gs:[0x60]; mov rax, [rax + 0x10]; ret
        let (_a1, read_img_base) = load(&[
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x40, 0x10, 0xC3,
        ]);
        let f_base: extern "win64" fn() -> u64 =
            unsafe { std::mem::transmute(read_img_base as usize) };
        assert_eq!(f_base(), 0x0000_7FF6_1000_0000);

        // mov rax, gs:[0x60]; mov rax, [rax + 0x20]; mov rax, [rax + 0x78]; ret (CommandLine.Buffer)
        let (_a2, read_cmdline_buf) = load(&[
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x40, 0x20, 0x48,
            0x8B, 0x40, 0x78, 0xC3,
        ]);
        let f_cmd: extern "win64" fn() -> *const u16 =
            unsafe { std::mem::transmute(read_cmdline_buf as usize) };
        let cmd_ptr = f_cmd();
        assert!(!cmd_ptr.is_null());
        let mut wide = Vec::new();
        for i in 0..64 {
            let u = unsafe { *cmd_ptr.add(i) };
            if u == 0 {
                break;
            }
            wide.push(u);
        }
        assert_eq!(
            String::from_utf16_lossy(&wide),
            r#""C:\Apps\demo.exe" --test"#
        );

        // mov rax, gs:[0x58]; mov rax, [rax]; mov rax, [rax]; ret
        let (_a3, read_tls0) = load(&[
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x00, 0x48, 0x8B,
            0x00, 0xC3,
        ]);
        let f_tls: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(read_tls0 as usize) };
        assert_eq!(f_tls(), 0xDEAD_BEEF_CAFE_BABE);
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

    #[test]
    fn mmap_wx_helpers_enforce_rx_ro_rw_and_zero_rwx_in_proc_maps() {
        let mut map = LinuxVmMapping::map_rw(PAGE_SIZE * 3).unwrap();
        // Page 0: RX stub (`mov eax, 123; ret`)
        map.as_mut_slice()[..6].copy_from_slice(&[0xB8, 123, 0, 0, 0, 0xC3]);
        // Page 1: RO data
        map.as_mut_slice()[PAGE_SIZE..PAGE_SIZE + 4].copy_from_slice(&99u32.to_le_bytes());
        // Page 2: RW data
        map.as_mut_slice()[PAGE_SIZE * 2..PAGE_SIZE * 2 + 4].copy_from_slice(&7u32.to_le_bytes());

        map.protect_range(0, PAGE_SIZE, LinuxVmProt::ExecuteRead)
            .unwrap();
        map.protect_range(PAGE_SIZE, PAGE_SIZE, LinuxVmProt::ReadOnly)
            .unwrap();
        map.protect_range(PAGE_SIZE * 2, PAGE_SIZE, LinuxVmProt::ReadWrite)
            .unwrap();

        let base = map.base_addr();
        assert_eq!(
            count_rwx_mappings_in_proc_maps(&[(base, map.size())]).unwrap(),
            0
        );
        assert_eq!(proc_maps_perms_for(base).unwrap().as_deref(), Some("r-xp"));
        assert_eq!(
            proc_maps_perms_for(base + PAGE_SIZE as u64)
                .unwrap()
                .as_deref(),
            Some("r--p")
        );
        assert_eq!(
            proc_maps_perms_for(base + (PAGE_SIZE * 2) as u64)
                .unwrap()
                .as_deref(),
            Some("rw-p")
        );

        let f: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(base as usize) };
        assert_eq!(f(), 123);
    }

    #[test]
    fn exit_guard_and_page_guard_signal_bridge_work_cleanly() {
        let _lock = LINUX_SIGNAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        extern "win64" fn helper_exit() -> u32 {
            unsafe { exit_current_guest_thread(42) }
        }
        let outcome =
            unsafe { call_win64_with_exit_guard(helper_exit as *const () as usize as u64, 0) };
        assert_eq!(outcome, GuestCallOutcome::ExitedViaJump(42));

        let _sig = GuestSignalBridge::install().unwrap();
        let before_faults = guard_faults_emulated();
        let mut guard_map = LinuxVmMapping::map_rw(PAGE_SIZE).unwrap();
        guard_map.as_mut_slice()[..4].copy_from_slice(&0x55AA_1234u32.to_le_bytes());
        register_guard_pages(guard_map.base_addr(), PAGE_SIZE, LinuxVmProt::ReadWrite).unwrap();

        // Reading triggers one-shot `PAGE_GUARD` fault -> signal handler restores RW -> read succeeds!
        let val = unsafe { (guard_map.base_addr() as usize as *const u32).read_volatile() };
        assert_eq!(val, 0x55AA_1234);
        assert!(guard_faults_emulated() > before_faults);
        unregister_guard_pages(guard_map.base_addr(), PAGE_SIZE);
    }

    #[test]
    fn teb_tls_slots_mirror_at_gs_0x1480_and_guard_slot_take_is_oneshot() {
        let teb = GuestTeb::install().unwrap();
        GuestTeb::set_current_tls_slot(5, 0xDEAD_BEEF_CAFE_BABE);
        GuestTeb::set_current_tls_slot(64, 0x1111_2222_3333_4444); // out of inline range -> no-op
                                                                   // SAFETY: `teb` is alive and `TEB_TLS_SLOTS + 5 * 8 < 0x2000`.
        let mirrored = unsafe { *((teb.address() as usize + TEB_TLS_SLOTS + 5 * 8) as *const u64) };
        assert_eq!(mirrored, 0xDEAD_BEEF_CAFE_BABE);

        let guard_map = LinuxVmMapping::map_rw(PAGE_SIZE).unwrap();
        register_guard_pages(guard_map.base_addr(), PAGE_SIZE, LinuxVmProt::ReadOnly).unwrap();
        assert_eq!(
            take_guard_page_prot(guard_map.base_addr()),
            Some(LinuxVmProt::ReadOnly)
        );
        assert_eq!(take_guard_page_prot(guard_map.base_addr()), None);
        guard_map
            .protect_range(0, PAGE_SIZE, LinuxVmProt::ReadWrite)
            .unwrap();
    }

    #[test]
    fn anon_shared_memfd_views_share_live_writes() {
        use std::os::unix::io::AsRawFd;
        let memfd = LinuxVmMapping::create_anon_shared_file(PAGE_SIZE).unwrap();
        let v1 = LinuxVmMapping::map_shared_fd_aligned(
            None,
            memfd.as_raw_fd(),
            0,
            PAGE_SIZE,
            65_536,
            LinuxVmProt::ReadWrite,
        )
        .unwrap();
        let v2 = LinuxVmMapping::map_shared_fd_aligned(
            None,
            memfd.as_raw_fd(),
            0,
            PAGE_SIZE,
            65_536,
            LinuxVmProt::ReadOnly,
        )
        .unwrap();
        assert_ne!(v1.base_addr(), v2.base_addr());
        // SAFETY: both views cover `PAGE_SIZE` bytes of the same `memfd`.
        unsafe {
            let p1 = v1.base_addr() as usize as *mut u32;
            let p2 = v2.base_addr() as usize as *const u32;
            for i in 0..8u32 {
                *p1.add(i as usize) = 0xCAFE_0000 ^ (i * 0x111);
            }
            for i in 0..8u32 {
                assert_eq!(*p2.add(i as usize), 0xCAFE_0000 ^ (i * 0x111));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dispatch_guest_veh_pointers_handles_software_exception() {
        use std::sync::atomic::{AtomicU32, AtomicU64};

        static LAST_CODE: AtomicU32 = AtomicU32::new(0);
        static LAST_ARG: AtomicU64 = AtomicU64::new(0);
        static HITS: AtomicU32 = AtomicU32::new(0);

        unsafe extern "win64" fn test_veh(ptrs: *mut *mut u8) -> i32 {
            let rec = *ptrs;
            let code = u32::from_le_bytes([*rec, *rec.add(1), *rec.add(2), *rec.add(3)]);
            if code == 0xE000_1234 {
                let mut arg_bytes = [0u8; 8];
                std::ptr::copy_nonoverlapping(rec.add(32), arg_bytes.as_mut_ptr(), 8);
                LAST_CODE.store(code, Ordering::Relaxed);
                LAST_ARG.store(u64::from_le_bytes(arg_bytes), Ordering::Relaxed);
                HITS.fetch_add(1, Ordering::Relaxed);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            0
        }

        LAST_CODE.store(0, Ordering::Relaxed);
        LAST_ARG.store(0, Ordering::Relaxed);
        HITS.store(0, Ordering::Relaxed);

        let handle = register_guest_veh(1, test_veh as *const () as usize);
        assert_ne!(handle, 0);

        let mut exc = [0u8; 152];
        exc[0..4].copy_from_slice(&0xE000_1234u32.to_le_bytes());
        exc[24..28].copy_from_slice(&1u32.to_le_bytes());
        exc[32..40].copy_from_slice(&0x1234_ABCDu64.to_le_bytes());
        let mut ctx = [0u8; 1232];

        let handled = unsafe { dispatch_guest_veh_pointers(exc.as_mut_ptr(), ctx.as_mut_ptr()) };
        assert!(handled);
        assert_eq!(HITS.load(Ordering::Relaxed), 1);
        assert_eq!(LAST_CODE.load(Ordering::Relaxed), 0xE000_1234);
        assert_eq!(LAST_ARG.load(Ordering::Relaxed), 0x1234_ABCD);

        exc[0..4].copy_from_slice(&0xE000_9999u32.to_le_bytes());
        let handled_other =
            unsafe { dispatch_guest_veh_pointers(exc.as_mut_ptr(), ctx.as_mut_ptr()) };
        assert!(!handled_other);
        assert_eq!(HITS.load(Ordering::Relaxed), 1);

        assert_eq!(unregister_guest_veh(handle), 1);
    }
}
