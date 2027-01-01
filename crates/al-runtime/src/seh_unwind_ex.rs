//! Extended Win64 x64 SEH / exception-handling primitives built on
//! [`crate::seh_unwind`] and [`crate::seh_dispatch`].
//!
//! Implements:
//! - [`rtl_capture_context`]: populates a 1232-byte Win64 `CONTEXT` buffer from a
//!   register snapshot with `CONTEXT_FULL` (`CONTEXT_AMD64 | CONTEXT_CONTROL |
//!   CONTEXT_INTEGER | CONTEXT_FLOATING_POINT`).
//! - [`execute_rtl_unwind_ex`]: frame-by-frame target/collided unwind loop (`RtlUnwindEx` /
//!   `RtlUnwind`) built on `SharedFunctionTableRegistry` + `virtual_unwind_step`.
//! - [`CScopeTable`] and [`c_specific_handler_dispatch`]: safe parsing and dispatch of
//!   Win64 `SCOPE_TABLE` records for `__C_specific_handler` in exception and unwind passes.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlcapturecontext
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtlunwindex
// Spec: https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64

use crate::seh::RuntimeFunctionEntry;
use crate::seh_dispatch::{
    context_bytes_to_unwind, read_u128_le, read_u32_le, read_u64_le, resolve_terminal_unwind_flags,
    write_unwind_to_context_bytes, GuestMemAccess, CTX_OFF_XMM0, MAX_VALID_USER_ADDR,
    MIN_VALID_GUEST_ADDR, WIN64_CONTEXT_SIZE,
};
#[cfg(test)]
use crate::seh_dispatch::{CTX_GP_OFFSETS, CTX_OFF_EFLAGS, CTX_OFF_RIP};
use crate::seh_unwind::{
    virtual_unwind_step, GuestMemReader, SharedFunctionTableRegistry, UnwindContext,
    UNW_FLAG_UHANDLER,
};
use al_core::AlError;
use al_loader::RuntimeFunction;
use std::collections::BTreeSet;

/// Win64 `CONTEXT_AMD64` architecture flag.
pub const CONTEXT_AMD64: u32 = 0x0010_0000;
/// Win64 `CONTEXT_CONTROL` flag (`SegSs`, `Rsp`, `SegCs`, `EFlags`, `Rip`).
pub const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x0000_0001;
/// Win64 `CONTEXT_INTEGER` flag (`Rax..R15`).
pub const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x0000_0002;
/// Win64 `CONTEXT_SEGMENTS` flag (`SegDs`, `SegEs`, `SegFs`, `SegGs`).
pub const CONTEXT_SEGMENTS: u32 = CONTEXT_AMD64 | 0x0000_0004;
/// Win64 `CONTEXT_FLOATING_POINT` flag (`FltSave`, `MxCsr`, `Xmm0..Xmm15`).
pub const CONTEXT_FLOATING_POINT: u32 = CONTEXT_AMD64 | 0x0000_0008;
/// Win64 `CONTEXT_DEBUG_REGISTERS` flag (`Dr0..Dr7`).
pub const CONTEXT_DEBUG_REGISTERS: u32 = CONTEXT_AMD64 | 0x0000_0010;
/// Win64 `CONTEXT_FULL` (`CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT`).
pub const CONTEXT_FULL: u32 = CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT;

/// Size of Windows x64 `EXCEPTION_RECORD` in bytes (`0x98`).
pub const WIN64_EXCEPTION_RECORD_SIZE: usize = 152;
/// Size of Windows x64 `DISPATCHER_CONTEXT` in bytes (`0x50`).
pub const WIN64_DISPATCHER_CONTEXT_SIZE: usize = 80;
/// Size of Windows x64 `UNWIND_HISTORY_TABLE` in bytes (`0xD8`).
pub const WIN64_UNWIND_HISTORY_TABLE_SIZE: usize = 216;
/// Maximum number of cached entries in a Win64 `UNWIND_HISTORY_TABLE`.
pub const UNWIND_HISTORY_TABLE_ENTRY_COUNT: usize = 12;
/// Maximum parameter count in a Win64 `EXCEPTION_RECORD`.
pub const EXCEPTION_MAXIMUM_PARAMETERS: usize = 15;

/// `EXCEPTION_RECORD::ExceptionFlags`: non-continuable exception.
pub const EXCEPTION_NONCONTINUABLE: u32 = 0x0000_0001;
/// `EXCEPTION_RECORD::ExceptionFlags`: unwind pass in progress.
pub const EXCEPTION_UNWINDING: u32 = 0x0000_0002;
/// `EXCEPTION_RECORD::ExceptionFlags`: exit unwind (`target_frame == 0`).
pub const EXCEPTION_EXIT_UNWIND: u32 = 0x0000_0004;
/// `EXCEPTION_RECORD::ExceptionFlags`: invalid stack encountered during dispatch.
pub const EXCEPTION_STACK_INVALID: u32 = 0x0000_0008;
/// `EXCEPTION_RECORD::ExceptionFlags`: nested exception during handler execution.
pub const EXCEPTION_NESTED_CALL: u32 = 0x0000_0010;
/// `EXCEPTION_RECORD::ExceptionFlags`: target frame reached during unwind.
pub const EXCEPTION_TARGET_UNWIND: u32 = 0x0000_0020;
/// `EXCEPTION_RECORD::ExceptionFlags`: collided unwind encountered.
pub const EXCEPTION_COLLIDED_UNWIND: u32 = 0x0000_0040;
/// Bitmask of all unwind-phase `EXCEPTION_RECORD::ExceptionFlags`.
pub const EXCEPTION_UNWIND: u32 = EXCEPTION_UNWINDING
    | EXCEPTION_EXIT_UNWIND
    | EXCEPTION_TARGET_UNWIND
    | EXCEPTION_COLLIDED_UNWIND;

/// Default NTSTATUS code synthesized by `RtlUnwindEx` when `ExceptionRecord` is null.
pub const STATUS_UNWIND: u32 = 0xC000_0027;

/// SEH filter return value: resume execution (`EXCEPTION_CONTINUE_EXECUTION`).
pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
/// SEH filter return value: continue searching outer scopes (`EXCEPTION_CONTINUE_SEARCH`).
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// SEH filter return value: transfer control to `__except` body (`EXCEPTION_EXECUTE_HANDLER`).
pub const EXCEPTION_EXECUTE_HANDLER: i32 = 1;

/// Default step budget for [`execute_rtl_unwind_ex`] protecting against cyclic stacks or handlers.
pub const MAX_UNWIND_EX_FRAMES: usize = 256;
/// Hard ceiling on caller-supplied `max_frames` for [`execute_rtl_unwind_ex`] / [`execute_rtl_unwind`].
pub const MAX_UNWIND_EX_FRAMES_HARD_CAP: usize = 4_096;
/// Sanity cap on `SCOPE_TABLE::Count` to prevent integer overflow or OOM from malformed tables.
pub const MAX_SCOPE_TABLE_ENTRIES: u32 = 65_536;

const SCOPE_ENTRY_SIZE: usize = 16;

const CTX_OFF_CONTEXT_FLAGS: usize = 0x30;
const CTX_OFF_MXCSR: usize = 0x34;
const CTX_OFF_SEG_CS: usize = 0x38;
const CTX_OFF_SEG_DS: usize = 0x3A;
const CTX_OFF_SEG_ES: usize = 0x3C;
const CTX_OFF_SEG_FS: usize = 0x3E;
const CTX_OFF_SEG_GS: usize = 0x40;
const CTX_OFF_SEG_SS: usize = 0x42;
const CTX_OFF_FLTSAVE_CW: usize = 0x100;
const CTX_OFF_FLTSAVE_MXCSR: usize = 0x118;
const CTX_OFF_FLTSAVE_MXCSR_MASK: usize = 0x11C;

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn is_plausible_guest_addr(addr: u64) -> bool {
    (MIN_VALID_GUEST_ADDR..MAX_VALID_USER_ADDR).contains(&addr)
}

fn is_plausible_guest_range(addr: u64, len: usize) -> bool {
    if addr < MIN_VALID_GUEST_ADDR {
        return false;
    }
    addr.checked_add(len as u64)
        .is_some_and(|end| end <= MAX_VALID_USER_ADDR)
}

/// Complete Win64 register snapshot captured by [`rtl_capture_context`].
///
/// Combines [`UnwindContext`] (`rax..r15`, `rip`, `eflags`, `xmm6..xmm15`) with
/// volatile XMM registers (`xmm0..xmm5`), `mxcsr`, x87 control word, and segment selectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaptureContextSnapshot {
    pub unwind: UnwindContext,
    pub xmm0: u128,
    pub xmm1: u128,
    pub xmm2: u128,
    pub xmm3: u128,
    pub xmm4: u128,
    pub xmm5: u128,
    pub mxcsr: u32,
    pub fp_control_word: u16,
    pub seg_cs: u16,
    pub seg_ds: u16,
    pub seg_es: u16,
    pub seg_fs: u16,
    pub seg_gs: u16,
    pub seg_ss: u16,
}

impl Default for CaptureContextSnapshot {
    fn default() -> Self {
        Self {
            unwind: UnwindContext {
                eflags: 0x0202,
                ..Default::default()
            },
            xmm0: 0,
            xmm1: 0,
            xmm2: 0,
            xmm3: 0,
            xmm4: 0,
            xmm5: 0,
            mxcsr: 0x1F80,
            fp_control_word: 0x027F,
            seg_cs: 0x0033,
            seg_ds: 0x002B,
            seg_es: 0x002B,
            seg_fs: 0x0053,
            seg_gs: 0x002B,
            seg_ss: 0x002B,
        }
    }
}

impl CaptureContextSnapshot {
    /// Builds a [`CaptureContextSnapshot`] from an [`UnwindContext`], filling segment
    /// selectors, `mxcsr`, and x87 control word with standard Win64 user-mode defaults.
    #[must_use]
    pub fn from_unwind_context(unwind: UnwindContext) -> Self {
        Self {
            unwind,
            ..Self::default()
        }
    }

    /// Reads any XMM register (`0..=15`).
    #[must_use]
    pub const fn xmm(&self, reg: u8) -> Option<u128> {
        match reg {
            0 => Some(self.xmm0),
            1 => Some(self.xmm1),
            2 => Some(self.xmm2),
            3 => Some(self.xmm3),
            4 => Some(self.xmm4),
            5 => Some(self.xmm5),
            6..=15 => self.unwind.xmm(reg),
            _ => None,
        }
    }

    /// Writes any XMM register (`0..=15`), returning `false` if `reg >= 16`.
    pub fn set_xmm(&mut self, reg: u8, val: u128) -> bool {
        match reg {
            0 => self.xmm0 = val,
            1 => self.xmm1 = val,
            2 => self.xmm2 = val,
            3 => self.xmm3 = val,
            4 => self.xmm4 = val,
            5 => self.xmm5 = val,
            6..=15 => {
                let _ = self.unwind.set_xmm(reg, val);
            }
            _ => return false,
        }
        true
    }

    /// Zeroes and encodes this snapshot into a 1232-byte Win64 `CONTEXT` buffer with
    /// `ContextFlags = CONTEXT_FULL`.
    pub fn populate_context_bytes(&self, raw: &mut [u8; WIN64_CONTEXT_SIZE]) {
        raw.fill(0);
        raw[CTX_OFF_CONTEXT_FLAGS..CTX_OFF_CONTEXT_FLAGS + 4]
            .copy_from_slice(&CONTEXT_FULL.to_le_bytes());
        raw[CTX_OFF_MXCSR..CTX_OFF_MXCSR + 4].copy_from_slice(&self.mxcsr.to_le_bytes());
        raw[CTX_OFF_SEG_CS..CTX_OFF_SEG_CS + 2].copy_from_slice(&self.seg_cs.to_le_bytes());
        raw[CTX_OFF_SEG_DS..CTX_OFF_SEG_DS + 2].copy_from_slice(&self.seg_ds.to_le_bytes());
        raw[CTX_OFF_SEG_ES..CTX_OFF_SEG_ES + 2].copy_from_slice(&self.seg_es.to_le_bytes());
        raw[CTX_OFF_SEG_FS..CTX_OFF_SEG_FS + 2].copy_from_slice(&self.seg_fs.to_le_bytes());
        raw[CTX_OFF_SEG_GS..CTX_OFF_SEG_GS + 2].copy_from_slice(&self.seg_gs.to_le_bytes());
        raw[CTX_OFF_SEG_SS..CTX_OFF_SEG_SS + 2].copy_from_slice(&self.seg_ss.to_le_bytes());

        raw[CTX_OFF_FLTSAVE_CW..CTX_OFF_FLTSAVE_CW + 2]
            .copy_from_slice(&self.fp_control_word.to_le_bytes());
        raw[CTX_OFF_FLTSAVE_MXCSR..CTX_OFF_FLTSAVE_MXCSR + 4]
            .copy_from_slice(&self.mxcsr.to_le_bytes());
        raw[CTX_OFF_FLTSAVE_MXCSR_MASK..CTX_OFF_FLTSAVE_MXCSR_MASK + 4]
            .copy_from_slice(&0x0000_FFFFu32.to_le_bytes());

        write_unwind_to_context_bytes(&self.unwind, raw);

        for reg in 0..=5u8 {
            if let Some(val) = self.xmm(reg) {
                let off = CTX_OFF_XMM0 + usize::from(reg) * 16;
                raw[off..off + 16].copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    /// Decodes `(ContextFlags, CaptureContextSnapshot)` from a raw 1232-byte Win64 `CONTEXT`.
    #[must_use]
    pub fn from_context_bytes(raw: &[u8; WIN64_CONTEXT_SIZE]) -> (u32, Self) {
        let flags = read_u32_le(raw, CTX_OFF_CONTEXT_FLAGS);
        let unwind = context_bytes_to_unwind(raw);
        let snapshot = Self {
            unwind,
            xmm0: read_u128_le(raw, CTX_OFF_XMM0),
            xmm1: read_u128_le(raw, CTX_OFF_XMM0 + 16),
            xmm2: read_u128_le(raw, CTX_OFF_XMM0 + 32),
            xmm3: read_u128_le(raw, CTX_OFF_XMM0 + 48),
            xmm4: read_u128_le(raw, CTX_OFF_XMM0 + 64),
            xmm5: read_u128_le(raw, CTX_OFF_XMM0 + 80),
            mxcsr: read_u32_le(raw, CTX_OFF_MXCSR),
            fp_control_word: read_u16_le(raw, CTX_OFF_FLTSAVE_CW),
            seg_cs: read_u16_le(raw, CTX_OFF_SEG_CS),
            seg_ds: read_u16_le(raw, CTX_OFF_SEG_DS),
            seg_es: read_u16_le(raw, CTX_OFF_SEG_ES),
            seg_fs: read_u16_le(raw, CTX_OFF_SEG_FS),
            seg_gs: read_u16_le(raw, CTX_OFF_SEG_GS),
            seg_ss: read_u16_le(raw, CTX_OFF_SEG_SS),
        };
        (flags, snapshot)
    }
}

/// Populates a 1232-byte Win64 `CONTEXT` buffer at `context_addr` from `snapshot`
/// (`RtlCaptureContext` semantics).
///
/// Validates `context_addr != 0` and writable 1232-byte bounds via [`GuestMemAccess`]
/// before writing. Returns `false` without partial writes on invalid/read-only buffers.
pub fn rtl_capture_context<M: GuestMemAccess + ?Sized>(
    mem: &M,
    context_addr: u64,
    snapshot: &CaptureContextSnapshot,
) -> bool {
    if !is_plausible_guest_range(context_addr, WIN64_CONTEXT_SIZE)
        || !mem.can_write(context_addr, WIN64_CONTEXT_SIZE)
    {
        return false;
    }
    let mut raw = [0u8; WIN64_CONTEXT_SIZE];
    snapshot.populate_context_bytes(&mut raw);
    mem.write_bytes(context_addr, &raw)
}

/// Reads and decodes a 1232-byte Win64 `CONTEXT` buffer from `context_addr`.
#[must_use]
pub fn read_captured_context_snapshot<M: GuestMemReader + ?Sized>(
    mem: &M,
    context_addr: u64,
) -> Option<(u32, CaptureContextSnapshot)> {
    if !is_plausible_guest_range(context_addr, WIN64_CONTEXT_SIZE) {
        return None;
    }
    let mut raw = [0u8; WIN64_CONTEXT_SIZE];
    if !mem.read_bytes(context_addr, &mut raw) {
        return None;
    }
    Some(CaptureContextSnapshot::from_context_bytes(&raw))
}

/// Win64 `EXCEPTION_DISPOSITION` returned by language-specific SEH routines such as
/// `__C_specific_handler`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExceptionDisposition {
    ExceptionContinueExecution = 0,
    ExceptionContinueSearch = 1,
    ExceptionNestedException = 2,
    ExceptionCollidedUnwind = 3,
}

/// Pure-Rust representation of the 152-byte Win64 `EXCEPTION_RECORD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Win64ExceptionRecord {
    pub exception_code: u32,
    pub exception_flags: u32,
    pub exception_record: u64,
    pub exception_address: u64,
    pub number_parameters: u32,
    pub exception_information: [u64; EXCEPTION_MAXIMUM_PARAMETERS],
}

impl Win64ExceptionRecord {
    /// Creates an exception record, clamping `params.len()` to [`EXCEPTION_MAXIMUM_PARAMETERS`].
    #[must_use]
    pub fn new(code: u32, flags: u32, address: u64, params: &[u64]) -> Self {
        let count = params.len().min(EXCEPTION_MAXIMUM_PARAMETERS);
        let mut info = [0u64; EXCEPTION_MAXIMUM_PARAMETERS];
        info[..count].copy_from_slice(&params[..count]);
        Self {
            exception_code: code,
            exception_flags: flags,
            exception_record: 0,
            exception_address: address,
            number_parameters: count as u32,
            exception_information: info,
        }
    }

    /// Returns the active slice of `ExceptionInformation` clamped to [`EXCEPTION_MAXIMUM_PARAMETERS`].
    #[must_use]
    pub fn active_parameters(&self) -> &[u64] {
        let count = (self.number_parameters as usize).min(EXCEPTION_MAXIMUM_PARAMETERS);
        &self.exception_information[..count]
    }

    /// Decodes a 152-byte little-endian Win64 `EXCEPTION_RECORD`.
    #[must_use]
    pub fn from_bytes(raw: &[u8; WIN64_EXCEPTION_RECORD_SIZE]) -> Self {
        let raw_count = read_u32_le(raw, 0x18);
        let clamped = raw_count.min(EXCEPTION_MAXIMUM_PARAMETERS as u32);
        let mut info = [0u64; EXCEPTION_MAXIMUM_PARAMETERS];
        for (idx, slot) in info.iter_mut().enumerate() {
            *slot = read_u64_le(raw, 0x20 + idx * 8);
        }
        Self {
            exception_code: read_u32_le(raw, 0x00),
            exception_flags: read_u32_le(raw, 0x04),
            exception_record: read_u64_le(raw, 0x08),
            exception_address: read_u64_le(raw, 0x10),
            number_parameters: clamped,
            exception_information: info,
        }
    }

    /// Encodes this record into a 152-byte Win64 `EXCEPTION_RECORD` byte buffer.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WIN64_EXCEPTION_RECORD_SIZE] {
        let mut raw = [0u8; WIN64_EXCEPTION_RECORD_SIZE];
        let clamped = self
            .number_parameters
            .min(EXCEPTION_MAXIMUM_PARAMETERS as u32);
        raw[0x00..0x04].copy_from_slice(&self.exception_code.to_le_bytes());
        raw[0x04..0x08].copy_from_slice(&self.exception_flags.to_le_bytes());
        raw[0x08..0x10].copy_from_slice(&self.exception_record.to_le_bytes());
        raw[0x10..0x18].copy_from_slice(&self.exception_address.to_le_bytes());
        raw[0x18..0x1C].copy_from_slice(&clamped.to_le_bytes());
        for (idx, val) in self.exception_information.iter().enumerate() {
            let off = 0x20 + idx * 8;
            raw[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
        raw
    }

    /// Safely reads a 152-byte Win64 `EXCEPTION_RECORD` from guest address `addr`.
    #[must_use]
    pub fn read_from_guest<M: GuestMemReader + ?Sized>(mem: &M, addr: u64) -> Option<Self> {
        if !is_plausible_guest_range(addr, WIN64_EXCEPTION_RECORD_SIZE) {
            return None;
        }
        let mut raw = [0u8; WIN64_EXCEPTION_RECORD_SIZE];
        if !mem.read_bytes(addr, &mut raw) {
            return None;
        }
        Some(Self::from_bytes(&raw))
    }

    /// Safely writes this 152-byte Win64 `EXCEPTION_RECORD` to guest address `addr`.
    pub fn write_to_guest<M: GuestMemAccess + ?Sized>(&self, mem: &M, addr: u64) -> bool {
        if !is_plausible_guest_range(addr, WIN64_EXCEPTION_RECORD_SIZE)
            || !mem.can_write(addr, WIN64_EXCEPTION_RECORD_SIZE)
        {
            return false;
        }
        mem.write_bytes(addr, &self.to_bytes())
    }
}

/// Pure-Rust representation of the 80-byte Win64 `DISPATCHER_CONTEXT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Win64DispatcherContext {
    pub control_pc: u64,
    pub image_base: u64,
    pub function_entry: Option<RuntimeFunction>,
    pub function_entry_addr: u64,
    pub establisher_frame: u64,
    pub target_ip: u64,
    pub context_record_addr: u64,
    pub language_handler: u64,
    pub handler_data: u64,
    pub history_table: u64,
    pub scope_index: u32,
}

impl Win64DispatcherContext {
    /// Serializes this struct into the 80-byte Win64 ABI `DISPATCHER_CONTEXT` layout.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WIN64_DISPATCHER_CONTEXT_SIZE] {
        let mut raw = [0u8; WIN64_DISPATCHER_CONTEXT_SIZE];
        raw[0x00..0x08].copy_from_slice(&self.control_pc.to_le_bytes());
        raw[0x08..0x10].copy_from_slice(&self.image_base.to_le_bytes());
        raw[0x10..0x18].copy_from_slice(&self.function_entry_addr.to_le_bytes());
        raw[0x18..0x20].copy_from_slice(&self.establisher_frame.to_le_bytes());
        raw[0x20..0x28].copy_from_slice(&self.target_ip.to_le_bytes());
        raw[0x28..0x30].copy_from_slice(&self.context_record_addr.to_le_bytes());
        raw[0x30..0x38].copy_from_slice(&self.language_handler.to_le_bytes());
        raw[0x38..0x40].copy_from_slice(&self.handler_data.to_le_bytes());
        raw[0x40..0x48].copy_from_slice(&self.history_table.to_le_bytes());
        raw[0x48..0x4C].copy_from_slice(&self.scope_index.to_le_bytes());
        raw
    }

    /// Decodes an 80-byte Win64 ABI `DISPATCHER_CONTEXT` buffer.
    #[must_use]
    pub fn from_bytes(raw: &[u8; WIN64_DISPATCHER_CONTEXT_SIZE]) -> Self {
        Self {
            control_pc: read_u64_le(raw, 0x00),
            image_base: read_u64_le(raw, 0x08),
            function_entry: None,
            function_entry_addr: read_u64_le(raw, 0x10),
            establisher_frame: read_u64_le(raw, 0x18),
            target_ip: read_u64_le(raw, 0x20),
            context_record_addr: read_u64_le(raw, 0x28),
            language_handler: read_u64_le(raw, 0x30),
            handler_data: read_u64_le(raw, 0x38),
            history_table: read_u64_le(raw, 0x40),
            scope_index: read_u32_le(raw, 0x48),
        }
    }
}

/// Mutable state passed to the caller-provided unwind handler callback on each frame
/// that specifies `UNW_FLAG_UHANDLER` during [`execute_rtl_unwind_ex`].
pub struct UnwindHandlerInvocation<'a> {
    pub exception_record: &'a mut Win64ExceptionRecord,
    pub establisher_frame: u64,
    pub context: &'a mut UnwindContext,
    pub context_addr: u64,
    pub dispatcher: &'a mut Win64DispatcherContext,
}

/// Terminal stop reason returned by [`execute_rtl_unwind_ex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtlUnwindExStopReason {
    /// Stopped at `target_frame` (or `target_ip` when `target_frame == 0`), setting `rax` and `rip`.
    TargetReached,
    /// Reached a null return address (`rip == 0`).
    ZeroRip,
    /// Reached a leaf or unregistered frame with no `.pdata` / dynamic function entry.
    LeafFrame,
    /// Detected a repeated `(rip, rsp)` pair while walking frames.
    CycleDetected,
    /// Exceeded the frame/collided-unwind step limit.
    MaxDepthReached,
    /// `virtual_unwind_step` failed due to malformed `UNWIND_INFO`, chain cycle, or unmapped stack.
    UnwindStepFailed,
    /// A required non-null pointer (`ContextRecord`, `ExceptionRecord`, or `HistoryTable`) failed bounds checks.
    InvalidPointer,
    /// A frame unwind handler returned an invalid unwind disposition (`ExceptionContinueExecution` or `ExceptionNestedException`).
    InvalidDisposition,
}

/// Summary report produced by `RtlUnwindEx` and `RtlUnwind`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtlUnwindExReport {
    pub stop_reason: RtlUnwindExStopReason,
    pub target_reached: bool,
    pub frames_unwound: usize,
    pub handlers_invoked: usize,
    pub collided_unwinds: usize,
    pub final_context: UnwindContext,
    pub final_exception_flags: u32,
}

enum UnwindContextBacking {
    Guest(u64),
    HostOnly,
}

impl UnwindContextBacking {
    fn guest_addr(&self) -> u64 {
        match self {
            Self::Guest(addr) => *addr,
            Self::HostOnly => 0,
        }
    }

    fn sync_from_unwind<M: GuestMemAccess + ?Sized>(
        &mut self,
        mem: &M,
        ctx: &UnwindContext,
    ) -> bool {
        match self {
            Self::Guest(addr) => {
                let mut raw = [0u8; WIN64_CONTEXT_SIZE];
                if !mem.read_bytes(*addr, &mut raw) {
                    return false;
                }
                write_unwind_to_context_bytes(ctx, &mut raw);
                mem.write_bytes(*addr, &raw)
            }
            Self::HostOnly => true,
        }
    }
}

struct HistoryRecorder {
    entries: Vec<(u64, u64)>,
    low_address: u64,
    high_address: u64,
}

impl HistoryRecorder {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(UNWIND_HISTORY_TABLE_ENTRY_COUNT),
            low_address: u64::MAX,
            high_address: 0,
        }
    }

    fn push(&mut self, image_base: u64, rf: RuntimeFunction, pinned_addr: u64) {
        if let (Some(begin_va), Some(end_va)) = (
            image_base.checked_add(u64::from(rf.begin_rva)),
            image_base.checked_add(u64::from(rf.end_rva)),
        ) {
            self.low_address = self.low_address.min(begin_va);
            self.high_address = self.high_address.max(end_va);
        }
        if self.entries.len() < UNWIND_HISTORY_TABLE_ENTRY_COUNT {
            self.entries.push((image_base, pinned_addr));
        }
    }

    fn flush<M: GuestMemAccess + ?Sized>(&self, mem: &M, history_table_addr: u64) {
        if history_table_addr == 0 || self.entries.is_empty() {
            return;
        }
        let mut raw = [0u8; WIN64_UNWIND_HISTORY_TABLE_SIZE];
        let count = self.entries.len().min(UNWIND_HISTORY_TABLE_ENTRY_COUNT);
        raw[0x00..0x04].copy_from_slice(&(count as u32).to_le_bytes());
        raw[0x07] = 1; // Once
        let low = if self.low_address == u64::MAX {
            0
        } else {
            self.low_address
        };
        raw[0x08..0x10].copy_from_slice(&low.to_le_bytes());
        raw[0x10..0x18].copy_from_slice(&self.high_address.to_le_bytes());
        for (idx, &(img_base, fn_ptr)) in self.entries.iter().take(count).enumerate() {
            let off = 0x18 + idx * 16;
            raw[off..off + 8].copy_from_slice(&img_base.to_le_bytes());
            raw[off + 8..off + 16].copy_from_slice(&fn_ptr.to_le_bytes());
        }
        let _ = mem.write_bytes(history_table_addr, &raw);
    }
}

fn sync_exception_flags<M: GuestMemAccess + ?Sized>(
    mem: &M,
    exception_record_addr: u64,
    exc_rec: &Win64ExceptionRecord,
) -> bool {
    if exception_record_addr == 0 {
        return true;
    }
    exc_rec.write_to_guest(mem, exception_record_addr)
}

fn resolve_uhandler_va<M: GuestMemReader + ?Sized>(
    mem: &M,
    image_base: u64,
    rf: RuntimeFunction,
    handler_rva: Option<u32>,
    handler_data_rva: Option<u32>,
) -> (u64, u64) {
    let Some(h_rva) = handler_rva else {
        return (0, 0);
    };
    let has_uhandler = resolve_terminal_unwind_flags(mem, image_base, rf)
        .is_some_and(|flags| (flags & UNW_FLAG_UHANDLER) != 0);
    if !has_uhandler {
        return (0, 0);
    }
    let Some(handler_va) = image_base
        .checked_add(u64::from(h_rva))
        .filter(|&va| is_plausible_guest_addr(va))
    else {
        return (0, 0);
    };
    let hdata_va = handler_data_rva
        .and_then(|rva| image_base.checked_add(u64::from(rva)))
        .filter(|&va| is_plausible_guest_addr(va))
        .unwrap_or(0);
    (handler_va, hdata_va)
}

fn finish_report(
    stop_reason: RtlUnwindExStopReason,
    frames_unwound: usize,
    handlers_invoked: usize,
    collided_unwinds: usize,
    final_context: UnwindContext,
    final_exception_flags: u32,
) -> RtlUnwindExReport {
    RtlUnwindExReport {
        stop_reason,
        target_reached: stop_reason == RtlUnwindExStopReason::TargetReached,
        frames_unwound,
        handlers_invoked,
        collided_unwinds,
        final_context,
        final_exception_flags,
    }
}

/// Core `RtlUnwindEx` frame-by-frame unwind engine.
///
/// Unwinds frames using `registry` + [`virtual_unwind_step`] until reaching `target_frame`
/// (or `target_ip` if `target_frame == 0`), or hitting a leaf frame, zero RIP, `(rip, rsp)`
/// cycle, or `max_frames` depth guard.
#[allow(clippy::too_many_arguments)]
pub fn execute_rtl_unwind_ex<M, P, F>(
    registry: &SharedFunctionTableRegistry,
    mem: &M,
    pin_entry: P,
    target_frame: u64,
    target_ip: u64,
    exception_record_addr: u64,
    return_value: u64,
    context_record_addr: u64,
    history_table_addr: u64,
    max_frames: usize,
    handler: F,
) -> RtlUnwindExReport
where
    M: GuestMemAccess + ?Sized,
    P: FnMut(u64, RuntimeFunction) -> *const RuntimeFunctionEntry,
    F: FnMut(&mut UnwindHandlerInvocation<'_>) -> ExceptionDisposition,
{
    if !is_plausible_guest_range(context_record_addr, WIN64_CONTEXT_SIZE)
        || !mem.can_write(context_record_addr, WIN64_CONTEXT_SIZE)
    {
        return finish_report(
            RtlUnwindExStopReason::InvalidPointer,
            0,
            0,
            0,
            UnwindContext::default(),
            0,
        );
    }
    let mut raw_ctx = [0u8; WIN64_CONTEXT_SIZE];
    if !mem.read_bytes(context_record_addr, &mut raw_ctx) {
        return finish_report(
            RtlUnwindExStopReason::InvalidPointer,
            0,
            0,
            0,
            UnwindContext::default(),
            0,
        );
    }
    let current_ctx = context_bytes_to_unwind(&raw_ctx);

    execute_rtl_unwind_core(
        registry,
        mem,
        pin_entry,
        target_frame,
        target_ip,
        exception_record_addr,
        return_value,
        UnwindContextBacking::Guest(context_record_addr),
        current_ctx,
        history_table_addr,
        max_frames,
        handler,
    )
}

/// Core `RtlUnwind` engine starting from a captured [`CaptureContextSnapshot`].
///
/// Captures `snapshot` into an internal 1232-byte Win64 `CONTEXT` (using `CONTEXT_FULL`),
/// avoiding any caller-supplied guest `CONTEXT` allocation while sharing the exact same
/// unwind, flag, and callback semantics as [`execute_rtl_unwind_ex`].
#[allow(clippy::too_many_arguments)]
pub fn execute_rtl_unwind<M, P, F>(
    registry: &SharedFunctionTableRegistry,
    mem: &M,
    pin_entry: P,
    target_frame: u64,
    target_ip: u64,
    exception_record_addr: u64,
    return_value: u64,
    snapshot: &CaptureContextSnapshot,
    max_frames: usize,
    handler: F,
) -> RtlUnwindExReport
where
    M: GuestMemAccess + ?Sized,
    P: FnMut(u64, RuntimeFunction) -> *const RuntimeFunctionEntry,
    F: FnMut(&mut UnwindHandlerInvocation<'_>) -> ExceptionDisposition,
{
    execute_rtl_unwind_core(
        registry,
        mem,
        pin_entry,
        target_frame,
        target_ip,
        exception_record_addr,
        return_value,
        UnwindContextBacking::HostOnly,
        snapshot.unwind,
        0,
        max_frames,
        handler,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_rtl_unwind_core<M, P, F>(
    registry: &SharedFunctionTableRegistry,
    mem: &M,
    mut pin_entry: P,
    target_frame: u64,
    mut target_ip: u64,
    exception_record_addr: u64,
    return_value: u64,
    mut ctx_backing: UnwindContextBacking,
    mut current_ctx: UnwindContext,
    history_table_addr: u64,
    max_frames: usize,
    mut handler: F,
) -> RtlUnwindExReport
where
    M: GuestMemAccess + ?Sized,
    P: FnMut(u64, RuntimeFunction) -> *const RuntimeFunctionEntry,
    F: FnMut(&mut UnwindHandlerInvocation<'_>) -> ExceptionDisposition,
{
    let max_frames = max_frames.min(MAX_UNWIND_EX_FRAMES_HARD_CAP);
    if exception_record_addr != 0
        && (!is_plausible_guest_range(exception_record_addr, WIN64_EXCEPTION_RECORD_SIZE)
            || !mem.can_write(exception_record_addr, WIN64_EXCEPTION_RECORD_SIZE))
    {
        return finish_report(
            RtlUnwindExStopReason::InvalidPointer,
            0,
            0,
            0,
            current_ctx,
            0,
        );
    }
    if history_table_addr != 0
        && (!is_plausible_guest_range(history_table_addr, WIN64_UNWIND_HISTORY_TABLE_SIZE)
            || !mem.can_write(history_table_addr, WIN64_UNWIND_HISTORY_TABLE_SIZE))
    {
        return finish_report(
            RtlUnwindExStopReason::InvalidPointer,
            0,
            0,
            0,
            current_ctx,
            0,
        );
    }

    let mut exc_rec = if exception_record_addr != 0 {
        let Some(parsed) = Win64ExceptionRecord::read_from_guest(mem, exception_record_addr) else {
            return finish_report(
                RtlUnwindExStopReason::InvalidPointer,
                0,
                0,
                0,
                current_ctx,
                0,
            );
        };
        parsed
    } else {
        Win64ExceptionRecord::new(STATUS_UNWIND, 0, current_ctx.rip, &[])
    };

    let base_unwind_flags = (exc_rec.exception_flags
        & !(EXCEPTION_TARGET_UNWIND | EXCEPTION_COLLIDED_UNWIND))
        | EXCEPTION_UNWINDING
        | if target_frame == 0 {
            EXCEPTION_EXIT_UNWIND
        } else {
            0
        };
    exc_rec.exception_flags = base_unwind_flags;
    if !sync_exception_flags(mem, exception_record_addr, &exc_rec) {
        return finish_report(
            RtlUnwindExStopReason::InvalidPointer,
            0,
            0,
            0,
            current_ctx,
            exc_rec.exception_flags,
        );
    }

    let mut visited = BTreeSet::new();
    let mut history = HistoryRecorder::new();
    let mut frames_unwound = 0usize;
    let mut handlers_invoked = 0usize;
    let mut collided_unwinds = 0usize;
    let mut total_steps = 0usize;
    let mut pending_collided: Option<Win64DispatcherContext> = None;

    loop {
        if let Some(mut collided_dc) = pending_collided.take() {
            if total_steps >= max_frames {
                history.flush(mem, history_table_addr);
                return finish_report(
                    RtlUnwindExStopReason::MaxDepthReached,
                    frames_unwound,
                    handlers_invoked,
                    collided_unwinds,
                    current_ctx,
                    exc_rec.exception_flags,
                );
            }
            total_steps += 1;
            collided_unwinds += 1;

            let is_target = target_frame != 0 && collided_dc.establisher_frame == target_frame;
            exc_rec.exception_flags = base_unwind_flags
                | EXCEPTION_COLLIDED_UNWIND
                | if is_target {
                    EXCEPTION_TARGET_UNWIND
                } else {
                    0
                };
            if !sync_exception_flags(mem, exception_record_addr, &exc_rec) {
                return finish_report(
                    RtlUnwindExStopReason::InvalidPointer,
                    frames_unwound,
                    handlers_invoked,
                    collided_unwinds,
                    current_ctx,
                    exc_rec.exception_flags,
                );
            }

            if collided_dc.language_handler != 0 {
                let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
                let disp = {
                    let mut inv = UnwindHandlerInvocation {
                        exception_record: &mut exc_rec,
                        establisher_frame: collided_dc.establisher_frame,
                        context: &mut current_ctx,
                        context_addr: ctx_backing.guest_addr(),
                        dispatcher: &mut collided_dc,
                    };
                    handler(&mut inv)
                };
                handlers_invoked += 1;
                let _ = sync_exception_flags(mem, exception_record_addr, &exc_rec);

                match disp {
                    ExceptionDisposition::ExceptionContinueSearch => {
                        exc_rec.exception_flags &= !EXCEPTION_COLLIDED_UNWIND;
                        let _ = sync_exception_flags(mem, exception_record_addr, &exc_rec);
                        if is_target {
                            current_ctx.rax = return_value;
                            current_ctx.rip = target_ip;
                            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
                            history.flush(mem, history_table_addr);
                            return finish_report(
                                RtlUnwindExStopReason::TargetReached,
                                frames_unwound,
                                handlers_invoked,
                                collided_unwinds,
                                current_ctx,
                                exc_rec.exception_flags,
                            );
                        }
                        let looked = if let Some(rf) = collided_dc.function_entry {
                            Some((collided_dc.image_base, rf))
                        } else {
                            registry.lookup(collided_dc.control_pc)
                        };
                        let Some((img_base, rf)) = looked else {
                            history.flush(mem, history_table_addr);
                            return finish_report(
                                RtlUnwindExStopReason::LeafFrame,
                                frames_unwound,
                                handlers_invoked,
                                collided_unwinds,
                                current_ctx,
                                exc_rec.exception_flags,
                            );
                        };
                        current_ctx.rip = collided_dc.control_pc;
                        if virtual_unwind_step(mem, img_base, rf, &mut current_ctx).is_err() {
                            history.flush(mem, history_table_addr);
                            return finish_report(
                                RtlUnwindExStopReason::UnwindStepFailed,
                                frames_unwound,
                                handlers_invoked,
                                collided_unwinds,
                                current_ctx,
                                exc_rec.exception_flags,
                            );
                        }
                        frames_unwound += 1;
                        let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
                        continue;
                    }
                    ExceptionDisposition::ExceptionCollidedUnwind => {
                        pending_collided = Some(collided_dc);
                        continue;
                    }
                    ExceptionDisposition::ExceptionContinueExecution
                    | ExceptionDisposition::ExceptionNestedException => {
                        let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
                        history.flush(mem, history_table_addr);
                        return finish_report(
                            RtlUnwindExStopReason::InvalidDisposition,
                            frames_unwound,
                            handlers_invoked,
                            collided_unwinds,
                            current_ctx,
                            exc_rec.exception_flags,
                        );
                    }
                }
            } else {
                exc_rec.exception_flags &= !EXCEPTION_COLLIDED_UNWIND;
                let _ = sync_exception_flags(mem, exception_record_addr, &exc_rec);
                if is_target {
                    current_ctx.rax = return_value;
                    current_ctx.rip = target_ip;
                    let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
                    history.flush(mem, history_table_addr);
                    return finish_report(
                        RtlUnwindExStopReason::TargetReached,
                        frames_unwound,
                        handlers_invoked,
                        collided_unwinds,
                        current_ctx,
                        exc_rec.exception_flags,
                    );
                }
                if collided_dc.control_pc != 0 {
                    current_ctx.rip = collided_dc.control_pc;
                }
            }
        }

        if current_ctx.rip == 0 {
            if target_frame == 0 && target_ip == 0 {
                current_ctx.rax = return_value;
            }
            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
            history.flush(mem, history_table_addr);
            return finish_report(
                RtlUnwindExStopReason::ZeroRip,
                frames_unwound,
                handlers_invoked,
                collided_unwinds,
                current_ctx,
                exc_rec.exception_flags,
            );
        }

        if target_frame == 0 && target_ip != 0 && current_ctx.rip == target_ip {
            exc_rec.exception_flags = base_unwind_flags | EXCEPTION_TARGET_UNWIND;
            let _ = sync_exception_flags(mem, exception_record_addr, &exc_rec);
            current_ctx.rax = return_value;
            current_ctx.rip = target_ip;
            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
            history.flush(mem, history_table_addr);
            return finish_report(
                RtlUnwindExStopReason::TargetReached,
                frames_unwound,
                handlers_invoked,
                collided_unwinds,
                current_ctx,
                exc_rec.exception_flags,
            );
        }

        if !visited.insert((current_ctx.rip, current_ctx.rsp)) {
            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
            history.flush(mem, history_table_addr);
            return finish_report(
                RtlUnwindExStopReason::CycleDetected,
                frames_unwound,
                handlers_invoked,
                collided_unwinds,
                current_ctx,
                exc_rec.exception_flags,
            );
        }

        if total_steps >= max_frames {
            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
            history.flush(mem, history_table_addr);
            return finish_report(
                RtlUnwindExStopReason::MaxDepthReached,
                frames_unwound,
                handlers_invoked,
                collided_unwinds,
                current_ctx,
                exc_rec.exception_flags,
            );
        }
        total_steps += 1;

        let Some((image_base, rf)) = registry.lookup(current_ctx.rip) else {
            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
            history.flush(mem, history_table_addr);
            return finish_report(
                RtlUnwindExStopReason::LeafFrame,
                frames_unwound,
                handlers_invoked,
                collided_unwinds,
                current_ctx,
                exc_rec.exception_flags,
            );
        };

        let pinned_addr = pin_entry(image_base, rf) as usize as u64;
        history.push(image_base, rf, pinned_addr);

        let frame_rip = current_ctx.rip;
        let mut next_ctx = current_ctx;
        let Ok(step) = virtual_unwind_step(mem, image_base, rf, &mut next_ctx) else {
            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
            history.flush(mem, history_table_addr);
            return finish_report(
                RtlUnwindExStopReason::UnwindStepFailed,
                frames_unwound,
                handlers_invoked,
                collided_unwinds,
                current_ctx,
                exc_rec.exception_flags,
            );
        };

        let is_target = target_frame != 0 && step.establisher_frame == target_frame;
        exc_rec.exception_flags = base_unwind_flags
            | if is_target {
                EXCEPTION_TARGET_UNWIND
            } else {
                0
            };
        if !sync_exception_flags(mem, exception_record_addr, &exc_rec) {
            return finish_report(
                RtlUnwindExStopReason::InvalidPointer,
                frames_unwound,
                handlers_invoked,
                collided_unwinds,
                current_ctx,
                exc_rec.exception_flags,
            );
        }

        let (handler_va, handler_data_va) =
            resolve_uhandler_va(mem, image_base, rf, step.handler_rva, step.handler_data_rva);

        if handler_va != 0 {
            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
            let mut dispatcher = Win64DispatcherContext {
                control_pc: frame_rip,
                image_base,
                function_entry: Some(rf),
                function_entry_addr: pinned_addr,
                establisher_frame: step.establisher_frame,
                target_ip,
                context_record_addr: ctx_backing.guest_addr(),
                language_handler: handler_va,
                handler_data: handler_data_va,
                history_table: history_table_addr,
                scope_index: 0,
            };
            let disp = {
                let mut inv = UnwindHandlerInvocation {
                    exception_record: &mut exc_rec,
                    establisher_frame: step.establisher_frame,
                    context: &mut current_ctx,
                    context_addr: ctx_backing.guest_addr(),
                    dispatcher: &mut dispatcher,
                };
                handler(&mut inv)
            };
            handlers_invoked += 1;
            let _ = sync_exception_flags(mem, exception_record_addr, &exc_rec);
            // MSVC x64 `__CxxFrameHandler3` updates `DispatcherContext->TargetIp` during
            // `EXCEPTION_TARGET_UNWIND` to the `catch` continuation address returned by the
            // catch funclet. Honor that updated `target_ip` before transferring control.
            if is_target && dispatcher.target_ip != 0 {
                target_ip = dispatcher.target_ip;
            }

            match disp {
                ExceptionDisposition::ExceptionContinueSearch => {}
                ExceptionDisposition::ExceptionCollidedUnwind => {
                    pending_collided = Some(dispatcher);
                    continue;
                }
                ExceptionDisposition::ExceptionContinueExecution
                | ExceptionDisposition::ExceptionNestedException => {
                    let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
                    history.flush(mem, history_table_addr);
                    return finish_report(
                        RtlUnwindExStopReason::InvalidDisposition,
                        frames_unwound,
                        handlers_invoked,
                        collided_unwinds,
                        current_ctx,
                        exc_rec.exception_flags,
                    );
                }
            }
        }

        if is_target {
            current_ctx.rax = return_value;
            current_ctx.rip = target_ip;
            let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
            history.flush(mem, history_table_addr);
            return finish_report(
                RtlUnwindExStopReason::TargetReached,
                frames_unwound,
                handlers_invoked,
                collided_unwinds,
                current_ctx,
                exc_rec.exception_flags,
            );
        }

        frames_unwound += 1;
        current_ctx = next_ctx;
        let _ = ctx_backing.sync_from_unwind(mem, &current_ctx);
    }
}

/// Single `SCOPE_RECORD` entry inside a Win64 `SCOPE_TABLE` (`HandlerData`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CScopeEntry {
    pub begin_address: u32,
    pub end_address: u32,
    pub handler_address: u32,
    pub jump_target: u32,
}

/// Parsed Win64 `SCOPE_TABLE` (`Count` + `[BeginAddress, EndAddress, HandlerAddress, JumpTarget]`)
/// used by `__C_specific_handler`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CScopeTable {
    pub entries: Vec<CScopeEntry>,
}

impl CScopeTable {
    /// Safely reads and validates a `SCOPE_TABLE` from guest address `addr`.
    ///
    /// Rejects null/out-of-range addresses, `Count > MAX_SCOPE_TABLE_ENTRIES`, integer
    /// overflow, and truncated reads without panicking or allocating huge buffers.
    pub fn read_from_guest<M: GuestMemReader + ?Sized>(
        mem: &M,
        addr: u64,
    ) -> Result<Self, AlError> {
        if !is_plausible_guest_addr(addr) {
            return Err(AlError::invalid_input(
                "runtime::seh_unwind_ex",
                format!("invalid SCOPE_TABLE address 0x{addr:016x}"),
            ));
        }
        let mut hdr = [0u8; 4];
        if !mem.read_bytes(addr, &mut hdr) {
            return Err(AlError::parse(
                "runtime::seh_unwind_ex",
                format!("failed to read SCOPE_TABLE header at 0x{addr:016x}"),
            ));
        }
        let count = u32::from_le_bytes(hdr);
        if count > MAX_SCOPE_TABLE_ENTRIES {
            return Err(AlError::parse(
                "runtime::seh_unwind_ex",
                format!("SCOPE_TABLE count {count} exceeds limit {MAX_SCOPE_TABLE_ENTRIES}"),
            ));
        }
        if count == 0 {
            return Ok(Self {
                entries: Vec::new(),
            });
        }
        let byte_len = usize::try_from(count)
            .ok()
            .and_then(|n| n.checked_mul(SCOPE_ENTRY_SIZE))
            .ok_or_else(|| AlError::parse("runtime::seh_unwind_ex", "SCOPE_TABLE size overflow"))?;
        let entries_addr = addr.checked_add(4).ok_or_else(|| {
            AlError::parse(
                "runtime::seh_unwind_ex",
                "SCOPE_TABLE entries address overflow",
            )
        })?;
        let end_addr = entries_addr.checked_add(byte_len as u64).ok_or_else(|| {
            AlError::parse("runtime::seh_unwind_ex", "SCOPE_TABLE end address overflow")
        })?;
        if end_addr > MAX_VALID_USER_ADDR {
            return Err(AlError::parse(
                "runtime::seh_unwind_ex",
                "SCOPE_TABLE spans past user-space boundary",
            ));
        }

        // Probe first and last entries before allocating `byte_len` bytes so corrupt
        // large counts targeting unmapped/truncated guest memory fail with zero heap spike.
        let mut probe = [0u8; SCOPE_ENTRY_SIZE];
        let last_entry_addr = end_addr - (SCOPE_ENTRY_SIZE as u64);
        if !mem.read_bytes(entries_addr, &mut probe) || !mem.read_bytes(last_entry_addr, &mut probe)
        {
            return Err(AlError::parse(
                "runtime::seh_unwind_ex",
                format!("truncated SCOPE_TABLE entries ({count} entries) at 0x{entries_addr:016x}"),
            ));
        }

        let mut buf = Vec::new();
        if buf.try_reserve_exact(byte_len).is_err() {
            return Err(AlError::parse(
                "runtime::seh_unwind_ex",
                format!("failed to reserve {byte_len} bytes for SCOPE_TABLE"),
            ));
        }
        buf.resize(byte_len, 0);
        if !mem.read_bytes(entries_addr, &mut buf) {
            return Err(AlError::parse(
                "runtime::seh_unwind_ex",
                format!("truncated SCOPE_TABLE entries ({count} entries) at 0x{entries_addr:016x}"),
            ));
        }
        let mut entries = Vec::new();
        if entries.try_reserve_exact(count as usize).is_err() {
            return Err(AlError::parse(
                "runtime::seh_unwind_ex",
                format!("failed to reserve {count} SCOPE_TABLE entries"),
            ));
        }
        for chunk in buf.chunks_exact(SCOPE_ENTRY_SIZE) {
            entries.push(CScopeEntry {
                begin_address: read_u32_le(chunk, 0),
                end_address: read_u32_le(chunk, 4),
                handler_address: read_u32_le(chunk, 8),
                jump_target: read_u32_le(chunk, 12),
            });
        }
        Ok(Self { entries })
    }

    /// Serializes this `SCOPE_TABLE` to little-endian guest bytes (`Count` + entries).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let count = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        let cap = self
            .entries
            .len()
            .saturating_mul(SCOPE_ENTRY_SIZE)
            .saturating_add(4);
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&count.to_le_bytes());
        for entry in &self.entries {
            out.extend_from_slice(&entry.begin_address.to_le_bytes());
            out.extend_from_slice(&entry.end_address.to_le_bytes());
            out.extend_from_slice(&entry.handler_address.to_le_bytes());
            out.extend_from_slice(&entry.jump_target.to_le_bytes());
        }
        out
    }
}

/// Result returned by an `__except` filter evaluation callback inside [`c_specific_handler_dispatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeFilterOutcome {
    /// Filter returned `EXCEPTION_CONTINUE_EXECUTION` (`-1`).
    ContinueExecution,
    /// Filter returned `EXCEPTION_CONTINUE_SEARCH` (`0`).
    ContinueSearch,
    /// Filter returned `EXCEPTION_EXECUTE_HANDLER` (`1`).
    ExecuteHandler,
    /// Filter raised or encountered a nested exception (`ExceptionNestedException`).
    NestedException,
}

impl ScopeFilterOutcome {
    /// Converts a raw Win32 filter integer (`-1`, `0`, `> 0`) to [`ScopeFilterOutcome`].
    #[must_use]
    pub const fn from_filter_code(code: i32) -> Self {
        if code < 0 {
            Self::ContinueExecution
        } else if code == 0 {
            Self::ContinueSearch
        } else {
            Self::ExecuteHandler
        }
    }
}

/// Result returned by a `__finally` termination callback inside [`c_specific_handler_dispatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeTerminationOutcome {
    /// `__finally` block finished normally.
    Completed,
    /// A collided unwind occurred while executing `__finally`.
    CollidedUnwind,
    /// A nested exception occurred while executing `__finally`.
    NestedException,
}

/// Outcome produced by [`c_specific_handler_dispatch`] (`__C_specific_handler`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CSpecificHandlerOutcome {
    /// Handler completed and returned an `EXCEPTION_DISPOSITION`.
    Disposition(ExceptionDisposition),
    /// Exception pass matched an `__except` filter returning `EXCEPTION_EXECUTE_HANDLER`.
    /// Caller should unwind to `(establisher_frame, jump_target_va)` via `RtlUnwindEx`.
    ExecuteHandler {
        scope_index: u32,
        jump_target_rva: u32,
        jump_target_va: u64,
    },
}

impl CSpecificHandlerOutcome {
    /// Extracts the `EXCEPTION_DISPOSITION` when this outcome is [`Self::Disposition`].
    #[must_use]
    pub const fn disposition(&self) -> Option<ExceptionDisposition> {
        match self {
            Self::Disposition(d) => Some(*d),
            Self::ExecuteHandler { .. } => None,
        }
    }

    /// Extracts `(jump_target_rva, jump_target_va)` when this outcome is [`Self::ExecuteHandler`].
    #[must_use]
    pub const fn jump_target(&self) -> Option<(u32, u64)> {
        match self {
            Self::ExecuteHandler {
                jump_target_rva,
                jump_target_va,
                ..
            } => Some((*jump_target_rva, *jump_target_va)),
            Self::Disposition(_) => None,
        }
    }
}

/// Dispatches Win64 `__C_specific_handler` over the guest `SCOPE_TABLE` referenced by
/// `dispatcher.handler_data`.
///
/// - In the **exception pass** (`(exception_flags & EXCEPTION_UNWIND) == 0`), scans scopes
///   from `dispatcher.scope_index` forward (inner before outer) for `__except` entries
///   (`jump_target != 0`) covering `control_pc - image_base`. Supports inline `handler_address == 1`
///   (`EXCEPTION_EXECUTE_HANDLER`) and calls `on_filter(filter_va, establisher_frame, index, entry)`
///   for function filters.
/// - In the **unwind pass** (`(exception_flags & EXCEPTION_UNWIND) != 0`), invokes matching
///   `__finally` handlers (`jump_target == 0`) via
///   `on_termination(handler_va, abnormal_termination, establisher_frame, index, entry)` until
///   reaching `target_ip` (when `EXCEPTION_TARGET_UNWIND` is set) or completing all enclosing scopes.
/// - Returns `ExceptionContinueSearch` safely on null, malformed, or out-of-range inputs.
pub fn c_specific_handler_dispatch<M, FF, TF>(
    mem: &M,
    exception_record: &Win64ExceptionRecord,
    establisher_frame: u64,
    dispatcher: &mut Win64DispatcherContext,
    mut on_filter: FF,
    mut on_termination: TF,
) -> CSpecificHandlerOutcome
where
    M: GuestMemReader + ?Sized,
    FF: FnMut(u64, u64, u32, CScopeEntry) -> ScopeFilterOutcome,
    TF: FnMut(u64, bool, u64, u32, CScopeEntry) -> ScopeTerminationOutcome,
{
    let Ok(scope_table) = CScopeTable::read_from_guest(mem, dispatcher.handler_data) else {
        return CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch);
    };

    let Some(control_rva_u64) = dispatcher.control_pc.checked_sub(dispatcher.image_base) else {
        return CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch);
    };
    let Ok(control_rva) = u32::try_from(control_rva_u64) else {
        return CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch);
    };

    let start_idx = dispatcher.scope_index as usize;
    if start_idx >= scope_table.entries.len() {
        return CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch);
    }

    let is_unwind = (exception_record.exception_flags & EXCEPTION_UNWIND) != 0;

    if !is_unwind {
        for (idx, &entry) in scope_table.entries.iter().enumerate().skip(start_idx) {
            if entry.begin_address >= entry.end_address
                || control_rva < entry.begin_address
                || control_rva >= entry.end_address
            {
                continue;
            }
            if entry.jump_target == 0 {
                continue;
            }

            dispatcher.scope_index = (idx + 1) as u32;
            let outcome = if entry.handler_address == 0 {
                ScopeFilterOutcome::ContinueSearch
            } else if entry.handler_address == 1 {
                ScopeFilterOutcome::ExecuteHandler
            } else {
                let Some(filter_va) = dispatcher
                    .image_base
                    .checked_add(u64::from(entry.handler_address))
                    .filter(|&va| is_plausible_guest_addr(va))
                else {
                    continue;
                };
                on_filter(filter_va, establisher_frame, idx as u32, entry)
            };

            match outcome {
                ScopeFilterOutcome::ContinueExecution => {
                    return CSpecificHandlerOutcome::Disposition(
                        ExceptionDisposition::ExceptionContinueExecution,
                    );
                }
                ScopeFilterOutcome::ContinueSearch => {}
                ScopeFilterOutcome::ExecuteHandler => {
                    let Some(jump_target_va) = dispatcher
                        .image_base
                        .checked_add(u64::from(entry.jump_target))
                        .filter(|&va| is_plausible_guest_addr(va))
                    else {
                        return CSpecificHandlerOutcome::Disposition(
                            ExceptionDisposition::ExceptionContinueSearch,
                        );
                    };
                    return CSpecificHandlerOutcome::ExecuteHandler {
                        scope_index: idx as u32,
                        jump_target_rva: entry.jump_target,
                        jump_target_va,
                    };
                }
                ScopeFilterOutcome::NestedException => {
                    return CSpecificHandlerOutcome::Disposition(
                        ExceptionDisposition::ExceptionNestedException,
                    );
                }
            }
        }
        return CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch);
    }

    let target_rva = if (exception_record.exception_flags & EXCEPTION_TARGET_UNWIND) != 0
        && dispatcher.target_ip != 0
    {
        let Some(rva_u64) = dispatcher.target_ip.checked_sub(dispatcher.image_base) else {
            return CSpecificHandlerOutcome::Disposition(
                ExceptionDisposition::ExceptionContinueSearch,
            );
        };
        let Ok(rva) = u32::try_from(rva_u64) else {
            return CSpecificHandlerOutcome::Disposition(
                ExceptionDisposition::ExceptionContinueSearch,
            );
        };
        Some(rva)
    } else {
        None
    };

    for (idx, &entry) in scope_table.entries.iter().enumerate().skip(start_idx) {
        if entry.begin_address >= entry.end_address
            || control_rva < entry.begin_address
            || control_rva >= entry.end_address
        {
            continue;
        }
        if let Some(tr) = target_rva {
            if (tr >= entry.begin_address && tr < entry.end_address)
                || (entry.jump_target != 0 && tr == entry.jump_target)
            {
                break;
            }
        }

        dispatcher.scope_index = (idx + 1) as u32;
        if entry.jump_target == 0 && entry.handler_address > 1 {
            let Some(term_va) = dispatcher
                .image_base
                .checked_add(u64::from(entry.handler_address))
                .filter(|&va| is_plausible_guest_addr(va))
            else {
                continue;
            };
            match on_termination(term_va, true, establisher_frame, idx as u32, entry) {
                ScopeTerminationOutcome::Completed => {}
                ScopeTerminationOutcome::CollidedUnwind => {
                    return CSpecificHandlerOutcome::Disposition(
                        ExceptionDisposition::ExceptionCollidedUnwind,
                    );
                }
                ScopeTerminationOutcome::NestedException => {
                    return CSpecificHandlerOutcome::Disposition(
                        ExceptionDisposition::ExceptionNestedException,
                    );
                }
            }
        }
    }

    CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch)
}

/// Unwind-pass convenience wrapper around [`c_specific_handler_dispatch`] returning
/// [`ExceptionDisposition`] directly for use inside `RtlUnwindEx` frame callbacks.
pub fn c_specific_handler_unwind<M, TF>(
    mem: &M,
    exception_record: &Win64ExceptionRecord,
    establisher_frame: u64,
    dispatcher: &mut Win64DispatcherContext,
    on_termination: TF,
) -> ExceptionDisposition
where
    M: GuestMemReader + ?Sized,
    TF: FnMut(u64, bool, u64, u32, CScopeEntry) -> ScopeTerminationOutcome,
{
    match c_specific_handler_dispatch(
        mem,
        exception_record,
        establisher_frame,
        dispatcher,
        |_, _, _, _| ScopeFilterOutcome::ContinueSearch,
        on_termination,
    ) {
        CSpecificHandlerOutcome::Disposition(d) => d,
        CSpecificHandlerOutcome::ExecuteHandler { .. } => {
            ExceptionDisposition::ExceptionContinueSearch
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seh_dispatch::SehDispatcher;
    use crate::seh_unwind::{
        GuestMemoryMap, UNW_FLAG_EHANDLER, UNW_FLAG_NHANDLER, UWOP_ALLOC_SMALL, UWOP_PUSH_NONVOL,
        UWOP_SAVE_XMM128, UWOP_SET_FPREG,
    };
    use std::ptr;

    #[derive(Default)]
    struct UnwindInfoBuilder {
        flags: u8,
        size_of_prolog: u8,
        frame_register: u8,
        frame_offset: u8,
        slots: Vec<[u8; 2]>,
        handler_rva: Option<u32>,
    }

    impl UnwindInfoBuilder {
        fn new(size_of_prolog: u8) -> Self {
            Self {
                size_of_prolog,
                ..Self::default()
            }
        }

        fn flags(mut self, flags: u8) -> Self {
            self.flags = flags;
            self
        }

        fn frame_reg(mut self, reg: u8, scaled_offset_16: u8) -> Self {
            self.frame_register = reg;
            self.frame_offset = scaled_offset_16;
            self
        }

        fn push_code1(mut self, code_offset: u8, op: u8, op_info: u8) -> Self {
            self.slots
                .push([code_offset, (op & 0x0F) | ((op_info & 0x0F) << 4)]);
            self
        }

        fn push_code_u16(mut self, code_offset: u8, op: u8, op_info: u8, operand: u16) -> Self {
            self.slots
                .push([code_offset, (op & 0x0F) | ((op_info & 0x0F) << 4)]);
            self.slots.push(operand.to_le_bytes());
            self
        }

        fn handler(mut self, rva: u32) -> Self {
            self.handler_rva = Some(rva);
            self
        }

        fn build(self) -> Vec<u8> {
            let mut out = vec![
                1 | ((self.flags & 0x1F) << 3),
                self.size_of_prolog,
                self.slots.len() as u8,
                (self.frame_register & 0x0F) | ((self.frame_offset & 0x0F) << 4),
            ];
            for slot in &self.slots {
                out.extend_from_slice(slot);
            }
            if self.slots.len() % 2 != 0 && self.handler_rva.is_some() {
                out.extend_from_slice(&[0u8, 0u8]);
            }
            if let Some(h) = self.handler_rva {
                out.extend_from_slice(&h.to_le_bytes());
            }
            out
        }
    }

    #[test]
    fn rtl_capture_context_populates_full_1232_byte_win64_context() {
        let ctx_addr = 0x0000_0200_0000_1000u64;
        let mut mem = GuestMemoryMap::new();
        mem.map_region(0x0000_0200_0000_0000, 0x4000);
        // Pre-fill buffer with 0xAA to prove RtlCaptureContext zeroes unused regions cleanly.
        mem.write_bytes(ctx_addr, &[0xAAu8; WIN64_CONTEXT_SIZE]);
        let safe_mem = crate::seh_dispatch::SafeGuestMemory::new(mem);

        let mut snap = CaptureContextSnapshot {
            unwind: UnwindContext {
                rip: 0x0000_0001_4000_5555,
                eflags: 0x0000_0246,
                ..Default::default()
            },
            xmm0: 0x0001_0002_0003_0004_0005_0006_0007_0008,
            xmm5: 0xF0F1_F2F3_F4F5_F6F7_F8F9_FAFB_FCFD_FEFF,
            mxcsr: 0x1F80,
            fp_control_word: 0x027F,
            seg_cs: 0x0033,
            seg_ds: 0x002B,
            seg_es: 0x002B,
            seg_fs: 0x0053,
            seg_gs: 0x002B,
            seg_ss: 0x002B,
            ..Default::default()
        };
        for reg in 0..16u8 {
            snap.unwind
                .set_gp(reg, 0x1000_0000_0000_0000 + u64::from(reg) * 0x1111)
                .unwrap();
        }
        for reg in 6..=15u8 {
            snap.unwind
                .set_xmm(
                    reg,
                    0xCAFE_0000_0000_0000_0000_0000_0000_0000 + u128::from(reg),
                )
                .unwrap();
        }

        assert!(rtl_capture_context(&safe_mem, ctx_addr, &snap));

        let mut raw = [0u8; WIN64_CONTEXT_SIZE];
        assert!(safe_mem.read_bytes(ctx_addr, &mut raw));
        assert_eq!(
            read_u32_le(&raw, CTX_OFF_CONTEXT_FLAGS),
            CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT
        );
        assert_eq!(read_u32_le(&raw, CTX_OFF_MXCSR), 0x1F80);
        assert_eq!(read_u32_le(&raw, CTX_OFF_FLTSAVE_MXCSR), 0x1F80);
        assert_eq!(read_u32_le(&raw, CTX_OFF_FLTSAVE_MXCSR_MASK), 0x0000_FFFF);
        assert_eq!(read_u16_le(&raw, CTX_OFF_FLTSAVE_CW), 0x027F);
        assert_eq!(read_u16_le(&raw, CTX_OFF_SEG_CS), 0x0033);
        assert_eq!(read_u16_le(&raw, CTX_OFF_SEG_SS), 0x002B);
        assert_eq!(read_u32_le(&raw, CTX_OFF_EFLAGS), 0x0000_0246);
        assert_eq!(read_u64_le(&raw, CTX_OFF_RIP), 0x0000_0001_4000_5555);
        for (reg, &off) in CTX_GP_OFFSETS.iter().enumerate() {
            assert_eq!(
                read_u64_le(&raw, off),
                0x1000_0000_0000_0000 + (reg as u64) * 0x1111
            );
        }
        assert_eq!(read_u128_le(&raw, CTX_OFF_XMM0), snap.xmm0);
        assert_eq!(read_u128_le(&raw, CTX_OFF_XMM0 + 5 * 16), snap.xmm5);
        assert_eq!(
            read_u128_le(&raw, CTX_OFF_XMM0 + 15 * 16),
            snap.unwind.xmm(15).unwrap()
        );
        // Reserved / P1Home..P6Home / Dr0..Dr7 fields were cleared cleanly.
        assert_eq!(read_u64_le(&raw, 0x00), 0);
        assert_eq!(read_u64_le(&raw, 0x48), 0);
        assert_eq!(read_u64_le(&raw, WIN64_CONTEXT_SIZE - 8), 0);

        let (flags, roundtrip) = read_captured_context_snapshot(&safe_mem, ctx_addr).unwrap();
        assert_eq!(flags, CONTEXT_FULL);
        assert_eq!(roundtrip, snap);

        // Null and truncated context buffers fail cleanly without partial writes.
        assert!(!rtl_capture_context(&safe_mem, 0, &snap));
        assert!(!rtl_capture_context(&safe_mem, ctx_addr + 0x2F00, &snap));
    }

    #[test]
    fn rtl_unwind_ex_unwinds_three_nested_frames_invokes_handlers_and_restores_target() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00E0_0000u64;
        let mut raw_mem = GuestMemoryMap::new();
        raw_mem.map_region(base, 0xA000);
        raw_mem.map_region(stack_base, 0x6000);

        // Frame 0 (inner): [0x1000..0x1080), push rbx, sub rsp 0x20, UHANDLER @ 0x7000
        let uw0 = UnwindInfoBuilder::new(8)
            .flags(UNW_FLAG_UHANDLER)
            .push_code1(8, UWOP_ALLOC_SMALL, 3) // 0x20 bytes
            .push_code1(1, UWOP_PUSH_NONVOL, 3) // RBX
            .handler(0x7000)
            .build();
        let hdata0_rva = 0x5000 + uw0.len() as u32;
        raw_mem.write_bytes(base + 0x5000, &uw0);
        raw_mem.write_u32(base + u64::from(hdata0_rva), 0x1111_0001);

        // Frame 1 (middle): [0x2000..0x2080), push r12, sub rsp 0x30, save xmm6 @ [rsp+0x10], EHANDLER|UHANDLER @ 0x7100
        let uw1 = UnwindInfoBuilder::new(14)
            .flags(UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)
            .push_code_u16(14, UWOP_SAVE_XMM128, 6, 1) // XMM6 @ +0x10
            .push_code1(8, UWOP_ALLOC_SMALL, 5) // 0x30 bytes
            .push_code1(2, UWOP_PUSH_NONVOL, 12) // R12
            .handler(0x7100)
            .build();
        let hdata1_rva = 0x5100 + uw1.len() as u32;
        raw_mem.write_bytes(base + 0x5100, &uw1);
        raw_mem.write_u32(base + u64::from(hdata1_rva), 0x2222_0002);

        // Frame 2 (target): [0x3000..0x3100), push rbp, sub rsp 0x20, frame reg RBP (offset 0), UHANDLER @ 0x7200
        let uw2 = UnwindInfoBuilder::new(10)
            .flags(UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER)
            .frame_reg(5, 0)
            .push_code1(10, UWOP_SET_FPREG, 0)
            .push_code1(6, UWOP_ALLOC_SMALL, 3) // 0x20 bytes
            .push_code1(1, UWOP_PUSH_NONVOL, 5) // RBP
            .handler(0x7200)
            .build();
        let hdata2_rva = 0x5200 + uw2.len() as u32;
        raw_mem.write_bytes(base + 0x5200, &uw2);
        raw_mem.write_u32(base + u64::from(hdata2_rva), 0x3333_0003);

        // Stack layout:
        // Frame 0 @ rsp0 = stack_base + 0x1000:
        //   [rsp0 + 0x20] = Frame 1's RBX (0x1111_AAAA_2222_BBBB)
        //   [rsp0 + 0x28] = caller RIP in Frame 1 (base + 0x2030)
        //   Frame 1's RSP = rsp1 = rsp0 + 0x30
        let rsp0 = stack_base + 0x1000;
        let frame1_rbx = 0x1111_AAAA_2222_BBBBu64;
        raw_mem.write_u64(rsp0 + 0x20, frame1_rbx);
        raw_mem.write_u64(rsp0 + 0x28, base + 0x2030);

        // Frame 1 @ rsp1 = rsp0 + 0x30:
        //   [rsp1 + 0x10] = Frame 2's XMM6
        //   [rsp1 + 0x30] = Frame 2's R12
        //   [rsp1 + 0x38] = caller RIP in Frame 2 (base + 0x3040)
        //   Frame 2's RSP = rsp2 = rsp1 + 0x40
        let rsp1 = rsp0 + 0x30;
        let frame2_xmm6 = 0x0123_4567_89AB_CDEF_1122_3344_5566_7788u128;
        let frame2_r12 = 0x4444_5555_6666_7777u64;
        raw_mem.write_u128(rsp1 + 0x10, frame2_xmm6);
        raw_mem.write_u64(rsp1 + 0x30, frame2_r12);
        raw_mem.write_u64(rsp1 + 0x38, base + 0x3040);

        // Frame 2 @ rsp2 = rsp1 + 0x40:
        //   RBP = rsp2 (since FrameOffset = 0), so EstablisherFrame of Frame 2 = rsp2!
        //   (If Frame 2 were unwound past itself, it would overwrite RBP & RSP with Frame 3's values.)
        let rsp2 = rsp1 + 0x40;
        let frame3_rbp = 0xDEAD_DEAD_DEAD_DEADu64;
        raw_mem.write_u64(rsp2 + 0x20, frame3_rbp);
        raw_mem.write_u64(rsp2 + 0x28, base + 0x4010);

        // Guest buffers for CONTEXT, EXCEPTION_RECORD, UNWIND_HISTORY_TABLE.
        let ctx_addr = stack_base + 0x3000;
        let exc_addr = stack_base + 0x3800;
        let hist_addr = stack_base + 0x3A00;
        let mem = crate::seh_dispatch::SafeGuestMemory::new(raw_mem);

        let exc = Win64ExceptionRecord::new(
            0xE06D_7363,
            EXCEPTION_NONCONTINUABLE,
            base + 0x1020,
            &[0x1993_0520],
        );
        assert!(exc.write_to_guest(&mem, exc_addr));

        let init_snap = CaptureContextSnapshot::from_unwind_context(UnwindContext {
            rip: base + 0x1020,
            rsp: rsp0,
            rbp: rsp2,
            rbx: 0xAAAA,
            r12: 0xBBBB,
            xmm6: 0x9999,
            ..Default::default()
        });
        assert!(rtl_capture_context(&mem, ctx_addr, &init_snap));

        let reg = SharedFunctionTableRegistry::new();
        reg.register_image_table(
            base,
            0xA000,
            &[
                RuntimeFunction {
                    begin_rva: 0x1000,
                    end_rva: 0x1080,
                    unwind_info_rva: 0x5000,
                },
                RuntimeFunction {
                    begin_rva: 0x2000,
                    end_rva: 0x2080,
                    unwind_info_rva: 0x5100,
                },
                RuntimeFunction {
                    begin_rva: 0x3000,
                    end_rva: 0x3100,
                    unwind_info_rva: 0x5200,
                },
            ],
        );

        let target_ip = base + 0x30C0;
        let return_value = 0xC000_0005u64;
        let mut seen_calls: Vec<(u64, u64, u32, u64)> = Vec::new();

        let report = execute_rtl_unwind_ex(
            &reg,
            &mem,
            |_, _| ptr::null(),
            rsp2,
            target_ip,
            exc_addr,
            return_value,
            ctx_addr,
            hist_addr,
            MAX_UNWIND_EX_FRAMES,
            |inv| {
                seen_calls.push((
                    inv.dispatcher.language_handler,
                    inv.establisher_frame,
                    inv.exception_record.exception_flags,
                    inv.dispatcher.handler_data,
                ));
                ExceptionDisposition::ExceptionContinueSearch
            },
        );

        assert_eq!(report.stop_reason, RtlUnwindExStopReason::TargetReached);
        assert!(report.target_reached);
        assert_eq!(report.frames_unwound, 2);
        assert_eq!(report.handlers_invoked, 3);
        assert_eq!(report.collided_unwinds, 0);

        // Verify handlers invoked inner-to-outer with exact flags.
        assert_eq!(
            seen_calls,
            vec![
                (
                    base + 0x7000,
                    rsp0,
                    EXCEPTION_NONCONTINUABLE | EXCEPTION_UNWINDING,
                    base + u64::from(hdata0_rva)
                ),
                (
                    base + 0x7100,
                    rsp1,
                    EXCEPTION_NONCONTINUABLE | EXCEPTION_UNWINDING,
                    base + u64::from(hdata1_rva)
                ),
                (
                    base + 0x7200,
                    rsp2,
                    EXCEPTION_NONCONTINUABLE | EXCEPTION_UNWINDING | EXCEPTION_TARGET_UNWIND,
                    base + u64::from(hdata2_rva)
                ),
            ]
        );

        // Verify final CONTEXT has target_frame's RSP/RBP/RBX/R12/XMM6 plus RAX=return_value and RIP=target_ip.
        let (_, final_snap) = read_captured_context_snapshot(&mem, ctx_addr).unwrap();
        assert_eq!(final_snap.unwind.rax, return_value);
        assert_eq!(final_snap.unwind.rip, target_ip);
        assert_eq!(final_snap.unwind.rsp, rsp2);
        assert_eq!(final_snap.unwind.rbp, rsp2);
        assert_eq!(final_snap.unwind.rbx, frame1_rbx);
        assert_eq!(final_snap.unwind.r12, frame2_r12);
        assert_eq!(final_snap.unwind.xmm6, frame2_xmm6);

        // Verify guest EXCEPTION_RECORD and UNWIND_HISTORY_TABLE were updated.
        let updated_exc = Win64ExceptionRecord::read_from_guest(&mem, exc_addr).unwrap();
        assert_eq!(
            updated_exc.exception_flags,
            EXCEPTION_NONCONTINUABLE | EXCEPTION_UNWINDING | EXCEPTION_TARGET_UNWIND
        );
        let mut hist_raw = [0u8; WIN64_UNWIND_HISTORY_TABLE_SIZE];
        assert!(mem.read_bytes(hist_addr, &mut hist_raw));
        assert_eq!(read_u32_le(&hist_raw, 0x00), 3);
        assert_eq!(read_u64_le(&hist_raw, 0x08), base + 0x1000);
        assert_eq!(read_u64_le(&hist_raw, 0x10), base + 0x3100);
    }

    #[test]
    fn rtl_unwind_collided_unwind_resumes_frame_handler_and_reaches_target() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_00F0_0000u64;
        let mut raw_mem = GuestMemoryMap::new();
        raw_mem.map_region(base, 0x8000);
        raw_mem.map_region(stack_base, 0x4000);

        let uw0 = UnwindInfoBuilder::new(4)
            .flags(UNW_FLAG_UHANDLER)
            .push_code1(4, UWOP_ALLOC_SMALL, 1) // 0x10
            .handler(0x7000)
            .build();
        let uw1 = UnwindInfoBuilder::new(4)
            .flags(UNW_FLAG_NHANDLER)
            .push_code1(4, UWOP_ALLOC_SMALL, 1)
            .build();
        raw_mem.write_bytes(base + 0x5000, &uw0);
        raw_mem.write_bytes(base + 0x5100, &uw1);

        let rsp0 = stack_base + 0x1000;
        let rsp1 = rsp0 + 0x18;
        raw_mem.write_u64(rsp0 + 0x10, base + 0x2010);
        raw_mem.write_u64(rsp1 + 0x10, 0);

        let mem = crate::seh_dispatch::SafeGuestMemory::new(raw_mem);
        let reg = SharedFunctionTableRegistry::new();
        reg.register_image_table(
            base,
            0x8000,
            &[
                RuntimeFunction {
                    begin_rva: 0x1000,
                    end_rva: 0x1060,
                    unwind_info_rva: 0x5000,
                },
                RuntimeFunction {
                    begin_rva: 0x2000,
                    end_rva: 0x2060,
                    unwind_info_rva: 0x5100,
                },
            ],
        );

        let snap = CaptureContextSnapshot::from_unwind_context(UnwindContext {
            rip: base + 0x1020,
            rsp: rsp0,
            ..Default::default()
        });

        let mut log: Vec<(u32, u32)> = Vec::new();
        let report = execute_rtl_unwind(
            &reg,
            &mem,
            |_, _| ptr::null(),
            rsp1,
            base + 0x2040,
            0,
            0x4242,
            &snap,
            MAX_UNWIND_EX_FRAMES,
            |inv| {
                log.push((
                    inv.dispatcher.scope_index,
                    inv.exception_record.exception_flags,
                ));
                if inv.dispatcher.scope_index == 0 {
                    inv.dispatcher.scope_index = 1;
                    ExceptionDisposition::ExceptionCollidedUnwind
                } else {
                    ExceptionDisposition::ExceptionContinueSearch
                }
            },
        );

        assert_eq!(report.stop_reason, RtlUnwindExStopReason::TargetReached);
        assert_eq!(report.collided_unwinds, 1);
        assert_eq!(report.handlers_invoked, 2);
        assert_eq!(report.frames_unwound, 1);
        assert_eq!(report.final_context.rax, 0x4242);
        assert_eq!(report.final_context.rip, base + 0x2040);
        assert_eq!(report.final_context.rsp, rsp1);
        assert_eq!(
            log,
            vec![
                (0, EXCEPTION_UNWINDING),
                (1, EXCEPTION_UNWINDING | EXCEPTION_COLLIDED_UNWIND),
            ]
        );
    }

    #[test]
    fn c_specific_handler_exception_and_unwind_passes_respect_nesting_and_target_ip() {
        let image_base = 0x0000_0001_4000_0000u64;
        let scope_addr = image_base + 0x6000;
        let mut raw_mem = GuestMemoryMap::new();
        raw_mem.map_region(image_base, 0x8000);

        // Inner-to-outer SCOPE_TABLE layout:
        // 0: [0x1040, 0x1060) __except filter=0x2000 -> jump=0x1065
        // 1: [0x1030, 0x1080) __finally handler=0x2100 (jump=0)
        // 2: [0x1020, 0x10C0) __except inline(1) -> jump=0x10C5
        // 3: [0x1000, 0x1200) __finally handler=0x2200 (jump=0, encloses jump=0x10C5!)
        let table = CScopeTable {
            entries: vec![
                CScopeEntry {
                    begin_address: 0x1040,
                    end_address: 0x1060,
                    handler_address: 0x2000,
                    jump_target: 0x1065,
                },
                CScopeEntry {
                    begin_address: 0x1030,
                    end_address: 0x1080,
                    handler_address: 0x2100,
                    jump_target: 0,
                },
                CScopeEntry {
                    begin_address: 0x1020,
                    end_address: 0x10C0,
                    handler_address: 1,
                    jump_target: 0x10C5,
                },
                CScopeEntry {
                    begin_address: 0x1000,
                    end_address: 0x1200,
                    handler_address: 0x2200,
                    jump_target: 0,
                },
            ],
        };
        raw_mem.write_bytes(scope_addr, &table.to_bytes());
        let mem = crate::seh_dispatch::SafeGuestMemory::new(raw_mem);
        let parsed = CScopeTable::read_from_guest(&mem, scope_addr).unwrap();
        assert_eq!(parsed, table);

        let est_frame = 0x0000_0000_007F_1000u64;

        // 1. Exception pass at 0x1050: inner filter matches first (inner before outer!).
        let exc = Win64ExceptionRecord::new(0xC000_0005, 0, image_base + 0x1050, &[]);
        let mut dc_inner = Win64DispatcherContext {
            control_pc: image_base + 0x1050,
            image_base,
            handler_data: scope_addr,
            ..Default::default()
        };
        let mut filter_calls = Vec::new();
        let out_inner = c_specific_handler_dispatch(
            &mem,
            &exc,
            est_frame,
            &mut dc_inner,
            |filter_va, frame, idx, _| {
                filter_calls.push((filter_va, frame, idx));
                ScopeFilterOutcome::ExecuteHandler
            },
            |_, _, _, _, _| unreachable!("__finally must not run in exception pass"),
        );
        assert_eq!(filter_calls, vec![(image_base + 0x2000, est_frame, 0)]);
        assert_eq!(
            out_inner,
            CSpecificHandlerOutcome::ExecuteHandler {
                scope_index: 0,
                jump_target_rva: 0x1065,
                jump_target_va: image_base + 0x1065,
            }
        );

        // 2. If inner filter returns ContinueSearch, falls through to outer inline(1) __except!
        let mut dc_outer = Win64DispatcherContext {
            control_pc: image_base + 0x1050,
            image_base,
            handler_data: scope_addr,
            ..Default::default()
        };
        let out_outer = c_specific_handler_dispatch(
            &mem,
            &exc,
            est_frame,
            &mut dc_outer,
            |_, _, _, _| ScopeFilterOutcome::ContinueSearch,
            |_, _, _, _, _| unreachable!("__finally must not run in exception pass"),
        );
        assert_eq!(
            out_outer,
            CSpecificHandlerOutcome::ExecuteHandler {
                scope_index: 2,
                jump_target_rva: 0x10C5,
                jump_target_va: image_base + 0x10C5,
            }
        );

        // 3. Filter returning ContinueExecution or NestedException maps to exact EXCEPTION_DISPOSITION.
        let mut dc_cont = Win64DispatcherContext {
            control_pc: image_base + 0x1050,
            image_base,
            handler_data: scope_addr,
            ..Default::default()
        };
        assert_eq!(
            c_specific_handler_dispatch(
                &mem,
                &exc,
                est_frame,
                &mut dc_cont,
                |_, _, _, _| ScopeFilterOutcome::ContinueExecution,
                |_, _, _, _, _| ScopeTerminationOutcome::Completed,
            ),
            CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueExecution)
        );
        let mut dc_nest = Win64DispatcherContext {
            control_pc: image_base + 0x1050,
            image_base,
            handler_data: scope_addr,
            ..Default::default()
        };
        assert_eq!(
            c_specific_handler_dispatch(
                &mem,
                &exc,
                est_frame,
                &mut dc_nest,
                |_, _, _, _| ScopeFilterOutcome::NestedException,
                |_, _, _, _, _| ScopeTerminationOutcome::Completed,
            ),
            CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionNestedException)
        );

        // 4. Out-of-range ControlPc (at exclusive end_address 0x10C0 or 0x1200) returns ContinueSearch.
        let mut dc_oor = Win64DispatcherContext {
            control_pc: image_base + 0x1200,
            image_base,
            handler_data: scope_addr,
            ..Default::default()
        };
        assert_eq!(
            c_specific_handler_dispatch(
                &mem,
                &exc,
                est_frame,
                &mut dc_oor,
                |_, _, _, _| panic!("must not invoke filter out of range"),
                |_, _, _, _, _| panic!("must not invoke finally out of range"),
            ),
            CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch)
        );

        // 5. Unwind pass with EXCEPTION_TARGET_UNWIND toward JumpTarget 0x10C5:
        // runs entry 1 (__finally @ 0x2100), skips entry 2 (JumpTarget == 0x10C5),
        // and does NOT run entry 3 (__finally @ 0x2200) because 0x10C5 is inside [0x1000, 0x1200).
        let unwind_exc = Win64ExceptionRecord::new(
            0xC000_0005,
            EXCEPTION_UNWINDING | EXCEPTION_TARGET_UNWIND,
            0,
            &[],
        );
        let mut dc_unwind = Win64DispatcherContext {
            control_pc: image_base + 0x1050,
            image_base,
            target_ip: image_base + 0x10C5,
            handler_data: scope_addr,
            ..Default::default()
        };
        let mut term_calls = Vec::new();
        let disp_unwind = c_specific_handler_unwind(
            &mem,
            &unwind_exc,
            est_frame,
            &mut dc_unwind,
            |term_va, abnormal, frame, idx, _| {
                term_calls.push((term_va, abnormal, frame, idx));
                ScopeTerminationOutcome::Completed
            },
        );
        assert_eq!(disp_unwind, ExceptionDisposition::ExceptionContinueSearch);
        assert_eq!(term_calls, vec![(image_base + 0x2100, true, est_frame, 1)]);

        // 6. Full unwind pass (no target in this frame) runs BOTH 0x2100 and 0x2200,
        // and CollidedUnwind preserves scope_index so resuming finishes 0x2200 cleanly.
        let full_unwind_exc = Win64ExceptionRecord::new(0xC000_0005, EXCEPTION_UNWINDING, 0, &[]);
        let mut dc_collided = Win64DispatcherContext {
            control_pc: image_base + 0x1050,
            image_base,
            handler_data: scope_addr,
            ..Default::default()
        };
        let mut ran = Vec::new();
        let d1 = c_specific_handler_unwind(
            &mem,
            &full_unwind_exc,
            est_frame,
            &mut dc_collided,
            |term_va, _, _, idx, _| {
                ran.push((idx, term_va));
                ScopeTerminationOutcome::CollidedUnwind
            },
        );
        assert_eq!(d1, ExceptionDisposition::ExceptionCollidedUnwind);
        assert_eq!(dc_collided.scope_index, 2);

        let d2 = c_specific_handler_unwind(
            &mem,
            &full_unwind_exc,
            est_frame,
            &mut dc_collided,
            |term_va, _, _, idx, _| {
                ran.push((idx, term_va));
                ScopeTerminationOutcome::Completed
            },
        );
        assert_eq!(d2, ExceptionDisposition::ExceptionContinueSearch);
        assert_eq!(
            ran,
            vec![(1, image_base + 0x2100), (3, image_base + 0x2200)]
        );
    }

    #[test]
    fn null_malformed_and_cycle_guards_never_panic() {
        let base = 0x0000_0001_4000_0000u64;
        let stack_base = 0x0000_0000_0080_0000u64;
        let mut raw_mem = GuestMemoryMap::new();
        raw_mem.map_region(base, 0x4000);
        raw_mem.map_region(stack_base, 0x2000);

        // Malformed SCOPE_TABLE with absurd count.
        let bad_scope_addr = base + 0x2000;
        raw_mem.write_u32(bad_scope_addr, u32::MAX);
        // Truncated SCOPE_TABLE claiming 10 entries when region ends early.
        let trunc_scope_addr = base + 0x3FF8;
        raw_mem.write_u32(trunc_scope_addr, 10);

        let mem = crate::seh_dispatch::SafeGuestMemory::new(raw_mem);
        let reg = SharedFunctionTableRegistry::new();

        // Read errors on malformed SCOPE_TABLE.
        assert!(CScopeTable::read_from_guest(&mem, 0).is_err());
        assert!(CScopeTable::read_from_guest(&mem, bad_scope_addr).is_err());
        assert!(CScopeTable::read_from_guest(&mem, trunc_scope_addr).is_err());

        // __C_specific_handler safe fallback on bad/null HandlerData & RIP < ImageBase.
        let exc = Win64ExceptionRecord::new(0xC000_0005, 0, base, &[]);
        let mut dc_bad = Win64DispatcherContext {
            control_pc: base + 0x100,
            image_base: base,
            handler_data: bad_scope_addr,
            ..Default::default()
        };
        assert_eq!(
            c_specific_handler_dispatch(
                &mem,
                &exc,
                stack_base,
                &mut dc_bad,
                |_, _, _, _| ScopeFilterOutcome::ExecuteHandler,
                |_, _, _, _, _| ScopeTerminationOutcome::Completed,
            ),
            CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch)
        );
        let mut dc_under = Win64DispatcherContext {
            control_pc: base - 1,
            image_base: base,
            handler_data: trunc_scope_addr,
            ..Default::default()
        };
        assert_eq!(
            c_specific_handler_dispatch(
                &mem,
                &exc,
                stack_base,
                &mut dc_under,
                |_, _, _, _| ScopeFilterOutcome::ExecuteHandler,
                |_, _, _, _, _| ScopeTerminationOutcome::Completed,
            ),
            CSpecificHandlerOutcome::Disposition(ExceptionDisposition::ExceptionContinueSearch)
        );

        // RtlUnwindEx invalid pointers with HostCheckedMemory (RO buffer & null pointers).
        let ro_buf = [0u8; WIN64_CONTEXT_SIZE];
        let mut valid_ctx = [0u8; WIN64_CONTEXT_SIZE];
        let mut small_rw = [0u8; 64];
        let mut hmem = crate::seh_dispatch::HostCheckedMemory::new();
        hmem.add_readable_slice(&ro_buf);
        hmem.add_writable_slice(&mut valid_ctx);
        hmem.add_writable_slice(&mut small_rw);

        let ro_addr = ro_buf.as_ptr() as usize as u64;
        let valid_ctx_addr = valid_ctx.as_mut_ptr() as usize as u64;
        let small_addr = small_rw.as_mut_ptr() as usize as u64;

        let null_rep = execute_rtl_unwind_ex(
            &reg,
            &hmem,
            |_, _| ptr::null(),
            0,
            0,
            0,
            0,
            0,
            0,
            MAX_UNWIND_EX_FRAMES,
            |_| ExceptionDisposition::ExceptionContinueSearch,
        );
        assert_eq!(null_rep.stop_reason, RtlUnwindExStopReason::InvalidPointer);

        let ro_rep = execute_rtl_unwind_ex(
            &reg,
            &hmem,
            |_, _| ptr::null(),
            0,
            0,
            0,
            0,
            ro_addr,
            0,
            MAX_UNWIND_EX_FRAMES,
            |_| ExceptionDisposition::ExceptionContinueSearch,
        );
        assert_eq!(ro_rep.stop_reason, RtlUnwindExStopReason::InvalidPointer);

        let bad_exc_rep = execute_rtl_unwind_ex(
            &reg,
            &hmem,
            |_, _| ptr::null(),
            0,
            0,
            small_addr, // < 152 bytes
            0,
            valid_ctx_addr,
            0,
            MAX_UNWIND_EX_FRAMES,
            |_| ExceptionDisposition::ExceptionContinueSearch,
        );
        assert_eq!(
            bad_exc_rep.stop_reason,
            RtlUnwindExStopReason::InvalidPointer
        );

        let bad_hist_rep = execute_rtl_unwind_ex(
            &reg,
            &hmem,
            |_, _| ptr::null(),
            0,
            0,
            0,
            0,
            valid_ctx_addr,
            small_addr, // < 216 bytes
            MAX_UNWIND_EX_FRAMES,
            |_| ExceptionDisposition::ExceptionContinueSearch,
        );
        assert_eq!(
            bad_hist_rep.stop_reason,
            RtlUnwindExStopReason::InvalidPointer
        );

        // Self-cycling collided unwind hits MaxDepthReached cleanly instead of hanging.
        let disp = SehDispatcher::new();
        let uw_cycle = UnwindInfoBuilder::new(0)
            .flags(UNW_FLAG_UHANDLER)
            .handler(0x2500)
            .build();
        assert!(mem.write_bytes(base + 0x2600, &uw_cycle));
        assert!(mem.write_u64(stack_base + 0x800, 0));
        disp.register_image_pdata(
            base,
            0x4000,
            &[RuntimeFunction {
                begin_rva: 0x1000,
                end_rva: 0x1080,
                unwind_info_rva: 0x2600,
            }],
        );
        let cycle_snap = CaptureContextSnapshot::from_unwind_context(UnwindContext {
            rip: base + 0x1020,
            rsp: stack_base + 0x800,
            ..Default::default()
        });
        assert!(disp.rtl_capture_context(&mem, stack_base + 0x1000, &cycle_snap));
        let loop_rep = execute_rtl_unwind_ex(
            disp.registry(),
            &mem,
            |_, _| ptr::null(),
            0,
            0,
            0,
            0,
            stack_base + 0x1000,
            0,
            8,
            |_| ExceptionDisposition::ExceptionCollidedUnwind,
        );
        assert_eq!(loop_rep.stop_reason, RtlUnwindExStopReason::MaxDepthReached);
        assert_eq!(loop_rep.collided_unwinds, 7);
    }
}
